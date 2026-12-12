# F1 — Post-Training Aşamaları ve İnsan Okuma Davranışı (Ana Araştırma ve Uygulama Planı)

> **Tek doğruluk kaynağı.** Son güncelleme: **12 Aralık 2026** (yeniden yapılandırma: biten işler arşive alındı; yalnız hedef, makalenin güncel hali ve kalan işler tutulur). Eski tam sürüm (haftalık plan, WP1.1–WP8.3, tamamlanmış kontrol listeleri, takvim tabloları, mekan ve köprü bölümleri): [archive/2026-12-12-research-plan-pre-restructure.md](archive/2026-12-12-research-plan-pre-restructure.md).
> **Makale:** **CogSci 2027** (1 Şubat 2027, 6 sayfa, arşivsel değil, çift kör) $\rightarrow$ uzun versiyon **TACL**. **Başlık (F, 12 Ara):** *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*.
> **Faz sırası (F, 12 Ara):** Wave 2 kapanışı $\rightarrow$ **Wave pre-3** (yazım öncesi her şey %100; çıkış kriteri "yalnız yazmak kaldı") $\rightarrow$ **Wave 3** (yazım; sonunda makale complete, gönderime hazır v1.0) $\rightarrow$ **Wave 3 sonrası (v1.x)**. Hafta numaraları artık geçerli değil; kesin tarihler F'de, yalnız 1 Şubat 2027 teslimi sabit.
> **Bulgu notları:** [Wave 1](notes/wave1-findings.md) · [Wave 2](notes/wave2-findings.md) · [Proje durumu](notes/project-status.md) · [Görev düzeyi uygulama planı](archive/2026-12-10-f1-wave2-implementation.md).

<sub><b>Lejant (renk teması):</b>
<span style="color:#16a34a">■ Tamamlandı / kesin sonuç</span> ·
<span style="color:#d97706">■ Kısmen doğrulandı / Wave 2 merge edildi (PR #1)</span> ·
<span style="color:#2563eb">■ Wave pre-3 işi</span> ·
<span style="color:#7c3aed">■ Wave 3 (yazım) işi</span> ·
<span style="color:#6b7280">■ Wave 3 sonrası (v1.x)</span> ·
<span style="color:#0d9488">■ Önceden kilitli (ön kayıt; değişmez)</span> ·
<span style="color:#db2777">■ F kararı bekleyen / risk</span></sub>

<sub>Not: GitHub web görünümü `style` niteliğini sildiği için renkler orada görünmez; VS Code veya yerel önizlemede görünür.</sub>
- **Roller:** **F** (ana yürütücü) checkpoint boru hattından yazıma kadar tüm işi uçtan uca yürütür. **E** (opsiyonel dilbilim ve hesaplamalı dilbilim danışmanı) gerektiğinde okuma ölçütü, yapı analizi ve psikodilbilimsel yorum için danışılır; şu an kesin aktif katılımcı değildir, `[E]` işleri varsayılan olarak F'dedir.
- **Kısıt:** İnsan deneyi yok; yalnızca açık veri + yapay zekâ. Tüm kod, figür ve makale çıktılarında **çift kör hijyen** zorunlu.
- **Tamamlananlar (özet):** **Wave 1** (veri, çıkarım, tanılar; `dd63f1b`) ve **Wave 2** (LME/CV, H1/H2/H3, önceden kilitli replikasyon, Tülu sıcaklık koşusu, keşifsel ekler) bitti; Wave 2 kodu ve dokümanları tamam, PR bekliyor (merge F'nin). Ayrıntı arşivde ve wave notlarında.

---

## 1. Hedef ↔ Makalenin Güncel Hali

**Hedef:** Wave 3 sonunda complete (gönderime hazır) v1.0. Birimler: $\Delta\text{LogLik}$ / PPP için $10^{-3}$ nat/gözlem. Sayılar [wave2-findings.md](notes/wave2-findings.md), [project-status.md](notes/project-status.md) ve `outputs/` CSV'lerinden; çelişkide CSV kazanır.

| Bileşen | Hedef (Wave 3 sonunda complete v1.0) | Güncel hal (12 Ara 2026) | Kalan iş / faz |
|---|---|---|---|
| **Araştırma sorusu ve çerçeve** | SFT → DPO → RLVR hangi aşama PPP'yi bozuyor ve neden; giriş insan dil işlemede beklenti temelli öngörü ve surprisal kuramıyla açılır (CogSci triage kalkanı); iddia göz takibine sınırlı | Soru ve çerçeve kilitli; başlık kararı verildi; Binz vd. (2026) ayrımı (uç noktalar vs. aşama aşama + okuma süresi PPP) belirlendi | Yazım: <span style="color:#7c3aed">Wave 3</span> |
| **H1 — kayıp var mı** | Birincil test (ort(DPO, RLVR) − SFT) ve keşif sonuçları net, çoklu karşılaştırma düzeltmeli | <span style="color:#d97706">**Kısmen doğrulandı.**</span> Kayıp yalnız DPO/RLVR'de; birincil testte anlamlı yer GECO, iki ailede: `olmo2_7b` −0,16 / −0,20, `olmo3_7b` −0,45 / −0,55 ($10^{-3}$ nat/gözlem; Base PPP'nin %7–18'i). Provo'da güç yetersiz, MECO-EN'de taban etkisi, Natural Stories (SPR) null. PPL 1,5–2,5 kat artıyor, PPP en fazla %18 düşüyor (afin değişmezlik) | BH-FDR + Holm (<span style="color:#2563eb">P1</span>); `olmo2_7b` GECO ($p$ = .011–.027) düzeltme sonrası durumu belirsiz. Yazım: <span style="color:#7c3aed">Wave 3</span> |
| **H2 — hangi aşama** | SFT'de saptanabilir kayıp yok, ana adım SFT → DPO; nötrlük iddiası yok | <span style="color:#16a34a">**Doğrulandı.**</span> SFT hiçbir hücrede anlamlı değil; SFT nötrlüğü TOST'ta hiçbir yerde gösterilemedi (güç yetersiz); OLMo-3 GECO'da SFT eşleştirilmiş-$T$ kaybı küçük ama saptanabilir ($\Delta_{\text{matched}}$ = −0,247, $p$ = 0,024; Bonferroni geçmez) | Metinde yalnız birincil $T=1$ testi için "saptanabilir kayıp yok", nüans keşifsel not. Yazım: <span style="color:#7c3aed">Wave 3</span> |
| **H3 — mekanizma / sıcaklık** | Sızıntısız $T^*$ ve $\Delta_{\text{matched}}$ ile kalibrasyon vs. yapısal artık ayrımı, "keşifsel" etiketli kısa paragraf | <span style="color:#16a34a">**Aileye bağlı, kısmen doğrulandı (kesin).**</span> OLMo-2 GECO: DPO −0,005 ($p$ = 0,958), RLVR −0,016 ($p$ = 0,865), Recovery$_{\text{matched}}$ 0,970 / 0,921: kayıp kapanıyor. OLMo-3 GECO: DPO −0,601, RLVR −0,596 ($p$ = 0,0002): sıcaklıkla giderilemeyen artık. Sekiz hücre (OLMo-2 × MECO-EN ve Natural Stories) $T^*$ ızgara üst ucunda (4.0): "alt sınır", hüküm yok. Mekanizma tek korpusa (GECO) dayanıyor. **Tülu 3 sıcaklık koşusu (betimleyici; Kilit 2 tanımsız):** GECO'da aşama başına sıcaklık eşlenince Base'e göre fark kalmadı (DPO +0,046, RLVR +0,049 ×10⁻³; $p$ ≈ 0,84), OneStop'ta kaldı (SFT/DPO/RLVR −0,265 / −0,263 / −0,276; $p$ 0,0002 / 0,0054 / 0,0020; üçü aynı Base ve aynı 30 kümeyi paylaşır); Provo ve MECO-EN anlamsız, MECO-EN dört hücre alt sınır (4.0); ayrıntı [wave2-findings.md](notes/wave2-findings.md) §9.4 | Tanı A, Tanı B (<span style="color:#2563eb">P3</span>, <span style="color:#2563eb">P4</span>); SFT-referanslı keşifsel ek (<span style="color:#2563eb">P1</span>); OLMo × OneStop sıcaklık koşusu (<span style="color:#2563eb">P10</span>). Kuyruk 5.0'a uzatılmaz (F, 12 Ara) |
| **Önceden kilitli replikasyon** | Kilit 1 ve Kilit 2 metinleriyle, keşiften ayrı katman olarak; Tülu kolu kilitli HK hükmü + 4 korpus forest plot + aynı cümlede FE | <span style="color:#16a34a">**OneStop kolları replike etti:**</span> (a) OLMo-2 $C$ = −0,228 [−0,331; −0,123], $p_{\text{Holm}}$ = 0,0008 (%8,8); (b) Olmo-3 −0,137 [−0,199; −0,075], 0,0006 (%5,4). **Tülu 3 meta belirsiz:** −0,331 [−0,717; +0,055], $p$ = 0,072; FE −0,319 [−0,391; −0,247]. 2×2: OneStop Var, Tülu Belirsiz. Kilit 2 (H3-R): ön koşul sağlanmadı, tanımsız. 28 hücrede `n_failed_folds = 0`. Tülu sıcaklık sonuçları betimleyici raporlandı (H3-R tanımsız; yukarıdaki H3 satırı) | Forest plot (<span style="color:#2563eb">P5</span>); makalede Tülu sıcaklık için ana metinde 1–2 cümle, 12 hücreli tablo ekte (<span style="color:#7c3aed">Wave 3</span>) |
| **Sağlamlık ve ikinci kanıt hattı** | Duyarlılık özeti, `go_past` ayrışması, atlama (`skipped_glmm`) paragrafı | GECO kaybı `go_past` dışındaki 8 duyarlılık varyantında korunuyor; `go_past` istisnası açık soru; atlama ikinci kanıt hattı; 248 hücrelik duyarlılık matrisi anonim OSF ekinde | Özet tablo (<span style="color:#2563eb">P5</span>); yazım: <span style="color:#7c3aed">Wave 3</span> |
| **Mekanizma tanıları** | Yapı analizi (sıklık, bağlam entropisi, bağımlılık mesafesi / garden-path), Tanı A (entropi dilimli $T^*$), Tanı B (Base top-k sıra tutarlılığı), Base–aşama profil korelasyonu | Base–aşama kelime surprisal korelasyonu mevcut (GECO Pearson $r$ = 0,89–0,95); OLMo-3 token sıra tanısı bitti; `linguistics.py` hazır (gold UD Spearman ρ = 0,709); Tanı A tasarımı yazılı, kilitlenmedi | <span style="color:#2563eb">P2</span>, <span style="color:#2563eb">P3</span>, <span style="color:#2563eb">P4</span> (<span style="color:#2563eb">Wave pre-3</span>) |
| **Keşifsel ekler** | "Sonradan eklenmiş, keşifsel" etiketiyle: nesil kalibrasyonu, Base sinyali–kayıp, birleşik meta-tahmin, ardışık kontrastlar | <span style="color:#16a34a">Hesaplandı</span> (`outputs/extras/`, `outputs/contrasts/`): GECO'da Base farkı 0,935 (OLMo-3 − OLMo-2) ve OLMo-3 kaybı 0,446 / 0,549; göz takibi meta-tahmini ($k$ = 3, HK) hiçbir kontrastta anlamlı değil | Figürleştirme (<span style="color:#2563eb">P5</span>) |
| **Figür ve tablolar** | Fig. 1 ana sonuç (3 aile yörüngeleri, ort(DPO, RLVR) − SFT, keşif ve replikasyon ayrı panel); Fig. 2 mekanizma (kalibrasyon + artık, PPL–PPP paneli); Fig. 3 istisnalar (Base PPP – kayıp); Tablo 1 korpus × aile; replikasyon forest plot; $\Delta_{\text{matched}}$ figürü; hepsi çift kör | <span style="color:#16a34a">Ham girdiler CSV olarak hazır</span>; `figures.py` yazılmadı | <span style="color:#2563eb">P5</span> (<span style="color:#2563eb">Wave pre-3</span>) |
| **Sayı kaynağı** | Makaledeki her sayı tek dosyadan gelir | <span style="color:#2563eb">Yok</span> | <span style="color:#2563eb">P6</span> (<span style="color:#2563eb">Wave pre-3</span>) |
| **LaTeX ve kaynakça** | CogSci şablonunda derlenen iskelet, `refs.bib` doğrulanmış kaynaklarla (§6) | Yerel texlive + latexmk kuruldu ve deneme derlemesiyle doğrulandı; resmi CogSci stil dosyası yok (F koyar); `refs.bib` yok | <span style="color:#2563eb">P7</span> (<span style="color:#2563eb">Wave pre-3</span>) |
| **Özet ve Giriş** | Kuribayashi / Aoyama / Binz boşluğu, H1–H3, katkı: aşama düzeyinde ayrıştırma + keşif ve replikasyon tasarımı | <span style="color:#7c3aed">Yazılmadı</span>; kaynak içerik §3 ve §6'da | <span style="color:#7c3aed">Wave 3</span> |
| **Yöntem** | Zincirler (OLMo 2 / Olmo 3 + Tülu 3 8B), korpuslar (Provo, GECO, MECO-EN; Natural Stories SPR ayrı; OneStop), LME/CV, $T$-scaling, replikasyon tasarımı | Protokol kilitli ve uygulandı (§3); <span style="color:#7c3aed">metin yok</span> | <span style="color:#7c3aed">Wave 3</span> |
| **Sonuçlar** | Keşif sonuçları, sağlamlık, replikasyon, mekanizma | Yukarıdaki satırlar; <span style="color:#7c3aed">metin yok</span> | <span style="color:#7c3aed">Wave 3</span> |
| **Tartışma** | Bilişsel çıkarım: tercih/ödül optimizasyonu erken öngörü sinyalinin göreli yapısını bozuyor, taklit öğrenmesi (SFT) koruyor | Taslak cümle yazılı; <span style="color:#7c3aed">metin yok</span> | <span style="color:#7c3aed">Wave 3</span> |
| **Sınırlılıklar ve hakem riskleri** | Yalnız İngilizce; 7–8B ölçek; ara aşama checkpoint'i açık aile sayısı az; Dundee yok (tek cümle: erişim olmadığı için açık korpuslar kullanıldı, OneStop önceden kilitli replikasyonu bunu telafi eder); altı hakem riski ([wave2-findings.md](notes/wave2-findings.md) §8.4) açıkça ele alınır | Riskler F kararıyla belirlendi: SFT nötrlüğü iddiası fazla güçlü (başlıkla çözüldü), etki küçük, ön eğitim genellemesi açık, göz takibiyle sınırlı, mekanizma tek korpus, referans seçimi (H3 "kalibrasyon" hükmü Base referanslı, H1 SFT referanslı; yanıt: SFT-referanslı keşifsel ek, P1) | <span style="color:#7c3aed">Wave 3</span> |
| **Çift kör, sayfa sınırı, teslim** | 6 sayfa (ekler dahil, kaynakça muaf), anonim, PCS ve AI beyanı tamam, 30–31 Ocak'ta erken yükleme | Kod ve `docs/` + `outputs/` için çift kör taraması temiz (`d9af495`); makale yok | <span style="color:#7c3aed">Wave 3</span> |

---

## 2. Kalan İşler

### <span style="color:#16a34a">2.1 Wave 2 kapanışı (tamamlandı)</span>

- [x] **Tülu sıcaklık koşusu (Görev 17 Adım 3).** Sonuçlar yalnız betimleyici raporlandı (H3-R tanımsız): [wave2-findings.md](notes/wave2-findings.md) §9.4.
- [x] **Tülu H3 dokümanı.** [wave2-findings.md](notes/wave2-findings.md) ve [project-status.md](notes/project-status.md) Tülu sıcaklık sonucunu içerir.
- [x] **Görev 19** (kapılar, çift kör taraması, final review düzeltmeleri, doküman güncellemesi). Geçici dizinler (`outputs/temperature_parts/`, `.superpowers/sdd/`) kapanışta F onayıyla silinir. Çıkış: Wave 2 kodu ve dokümanları tamam; `main`'e PR → merge F'nin.

### <span style="color:#2563eb">2.2 Wave pre-3 — yazım öncesi her şey %100</span>

**Çıkış kriteri: "yalnız yazmak kaldı."** Yazım sırasında yeni analiz, sayı, figür, kaynak veya şablon işi gerekmez. Başlangıç: Wave 2 kapanışı. Tarihler F'de.

- [ ] **P1 [F] Çoklu karşılaştırma (WP5.2).** 24 hücre Base kontrastı keşifsel BH-FDR (ana) + Holm. **Aile tanımı (F, 12 Ara):** keşif 24 hücre ve Tülu 12 hücre **ayrı aile**; her biri kendi içinde düzeltilir (36'lık havuz yok). **Keşifsel ek:** SFT-referanslı eşleştirilmiş $\Delta$ (aşama − SFT; aynı küme-bootstrap ve işaret çevirme), makalede ekte, "keşifsel" etiketli; amaç referans seçimi riskine yanıt ([wave2-findings.md](notes/wave2-findings.md) §8.4 risk 6). Çıkış: düzeltilmiş $p$ tablosu CSV'de; `olmo2_7b` GECO kaybının durumu belli; SFT-referanslı tablo CSV'de.
- [ ] **P2 [E/F] Yapı analizi (WP5.1).** Aşamalar arası bozulmayı kelime sıklığı çeyrekleri, bağlam entropisi dilimleri ve sözdizimsel zorluk (garden-path, bağımlılık mesafesi) alt kümelerinde analiz et (`linguistics.py` hazır). Çıkış: alt grup sonuç tablosu ve "makaleye girer / girmez" kararı.
- [ ] **P3 [F] Tanı A, entropi dilimli $T^*$ (keşifsel mekanizma tanısı).** Tasarım ve yorum kuralı koşudan önce burada yazılıdır; **tek kaynak bu madde** (diğer dokümanlar buraya bağlanır):
  - Dilim sınırları: Base $H(P)$ (kelimenin ilk alt-token'ı) tersilleri, her fold'da **yalnız iç-CV eğitim katından** hesaplanır (tüm veriden önceden sabitlenmez; sızıntısız).
  - Base ve Aşama'ya simetrik 3-dilimli $T^*$ (aynı dilim sınırları); spillover kelimeleri kendi diliminin $T^*$'ını alır.
  - Tek birleşik LME, out-of-fold; Base ve Aşama'da birebir aynı arama algoritması (koordinat bazlı) ve aynı iç katlar. Dilim başına ayrı $T^*$ esneklik kazandırdığı için Base'e de aynı dilimli $T^*$ verilir (adil karşılaştırma).
  - $\Delta_{\text{matched,binned}} = \text{PPP}(S, T^*_{S,\text{bin}}) - \text{PPP}(\text{Base}, T^*_{B,\text{bin}})$; belirsizlik $\Delta_{\text{matched}}$ ile aynı (eşleştirilmiş küme bootstrap $B=2000$, işaret çevirmeli $p$ $B=5000$, tohum 42, `row_uid` eşleşmesi).
  - **Yorum kuralı (veriden önce, keşifsel etiketli):** OLMo-3 GECO DPO/RLVR artığı ($-0{,}601 / -0{,}596 \times 10^{-3}$) dilimli eşleştirmede %95 GA'sı 0'ı içerecek şekilde kapanırsa $\rightarrow$ bağlama-bağlı (heterojen) kalibrasyon desteklenir; GA 0'ın altında kalırsa $\rightarrow$ yapısal sıralama kayması güçlenir. Hüküm nedensel değil, betimleyicidir.
  - Çıkış: tasarım kilitlendi (bu madde), koşu bitti, sonuç yazıldı.
- [ ] **P4 [F] Tanı B.** Base top-50 / top-100 token kümesi içinde Spearman / Kendall (`val_logits.npz`). Gözlenen kelime surprisal'ı Base↔aşama $r/\rho$ zaten var (`outputs/extras/base_stage_correlation.csv`). Çıkış: sonuç CSV'si + bir cümlelik yorum.
- [ ] **P5 [F/E] Nihai figürler ve tablolar (WP5.3, `src/posttrain_rt/figures.py`).** Ana PPP figürü; replikasyon forest plot (kilitli HK hükmü + FE aynı cümlede: "Kilit 1'de önceden belirtilmiş duyarlılık, hükmü değiştirmez"); $\Delta_{\text{matched}}$ figürü; Base sinyali–kayıp figürü; Tablo 1 ve özet tablolar; çift kör. Çıkış: figür ve tablolar dondu, yazımda değişmez.
- [ ] **P6 [F] Makale sayı kaynağı.** Tek dosya; makaledeki her sayı buradan gelir. Çıkış: dosya üretiliyor, her sayı CSV'ye izlenebilir.
- [ ] **P7 [F] LaTeX altyapısı.** CogSci şablonu, derleme yolu yerel texlive + latexmk (kuruldu ve doğrulandı); eksik: resmi CogSci stil dosyası (F koyar); `refs.bib` §6'daki doğrulanmış kaynaklarla; figürlerle derlenen iskelet (metin yok). Çıkış: iskelet hatasız derleniyor, sayfa sayacı çalışıyor.
- [ ] **P8 [F] Açık kararların kapanması.** Karar alındı: özel token maskeleme + yeniden koşu **yapılmaz** (F, 12 Ara; sınırlılık notu, hakem isterse v1.x). **Karar alındı (F, 12 Ara):** Tülu MECO-EN sınır hücreleri kuyruksuz kalır, "alt sınır (ızgara üst ucu 4.0)" (OLMo kararıyla tutarlı). Kalan: resmi CogSci stil dosyası (F koyar, P7) ve kesin tarihler. Çıkış: açık karar listesi boş.
- [ ] **P10 [F] OLMo × OneStop sıcaklık koşusu (F kararı, 12 Ara; P9'dan önce biter).** OLMo-2 ve OLMo-3 × OneStop: nested-CV $T^*$ (Tülu ile aynı protokol), $\Delta_{\text{matched}}$ (Base referanslı) ve SFT-referanslı keşifsel ek. OneStop çıkarımı hazır (`outputs/replication/inference/`); yerel ~2–3 saat (CPU/Julia), GPU/Modal yok. Amaç: Tülu'da OneStop'ta kalan farkın Llama'ya mı, korpusa mı özgü olduğunu ayırmak ([wave2-findings.md](notes/wave2-findings.md) §9.4). Yorum kuralı (öneri; F onayı bekliyor, koşudan önce kesinleşir): OLMo'da da OneStop'ta fark kalırsa korpusa özgü okuma; OLMo OneStop'ta kapanırsa Tülu'ya özgü okuma. Betimleyicidir; Kilit 2'yi değiştirmez. Çıkış: sonuç CSV'si (`outputs/replication/temperature/` altında ayrı alt dizin) + iki cümlelik yorum.
- [ ] **P11 Metin örnekleri + göreli etki büyüklüğü (F kararı, 12 Ara; P9'dan önce biter).** (a) Aynı cümlede Base vs DPO/RLVR surprisal'ı insan okuma süresiyle yan yana gösteren, kural-tabanlı seçilmiş örnek kelime/cümle tablosu (örnekleyici, temsilî değil diye etiketlenir; seçim kuralı önceden yazılır); (b) her ana sonuçla birlikte göreli büyüklük (kayıp / Base PPP, %) raporu. Kaynak: `val_logits.npz`, `outputs/extras/`, `outputs/contrasts/`. GPU yok. Çıkış: P5 figür/tablo listesine girer.
- [ ] **P9 Wave pre-3 kapanışı.** Kapılar (`ruff`, `mypy`, `pytest`), çift kör taraması, PR. Çıkış: P1–P8 ve P10 bitti; tüm deneyler, istatistikler, figürler, tablolar, sayı kaynağı ve LaTeX iskeleti dondu ("Kapı 2").

### <span style="color:#7c3aed">2.3 Wave 3 — yazım (sonunda makale complete, gönderime hazır v1.0)</span>

**Biçim:** LaTeX, CogSci şablonu. Sayfa planı (güncel hale göre; ayrıntı §1): S1 motivasyon, boşluk, H1–H3, katkı · S2 zincirler, korpuslar, protokol, birincil test · S3 keşif sonuçları (PPL–PPP ayrışması, nesil kalibrasyonu, meta-tahmin, Base sinyali–kayıp) · S4 sağlamlık ve replikasyon · S5 mekanizma ($T^*$, $T_{\text{eq}}$, profil korelasyonu, yer kalırsa yapı analizi) · S6 bilişsel çıkarım ve sınırlılıklar.

- [ ] **Bölümler.** Özet, Giriş, Yöntem, Sonuçlar, Tartışma, Sınırlılıklar yazıldı. Çıkış: tam 6 sayfalık ilk taslak.
- [ ] **Birleştirme.** CogSci şablonunda tek PDF. Çıkış: derleniyor, 6 sayfa sınırı içinde.
- [ ] **İç hakemlik.** Metni CogSci triage riskine karşı "insan dil işlemlemesi iddiası" açısından eleştirel oku; fazla teknik ayrıntıyı sadeleştir; altı hakem riski metinde ele alınmış. Çıkış: kalan itiraz listesi boş.
- [ ] **Çift kör temizlik.** Yazar adı, kurum, HuggingFace/GitHub/Modal kullanıcı adları, yerel yollar, PDF üstverisi; ek materyal deposu anonim. Çıkış: grep 0.
- [ ] **Sayfa sınırı ve son kontroller.** Ekler 6 sayfaya dahil (yalnız kaynakça muaf); üretken AI beyanı ayrı bölümde; PCS hesapları son tarihten en az iki hafta önce; dosya adı kuralı; son literatür taraması (`arXiv 2605+`, "reading time", "post-training"); kaynakça tutarlılığı.
- [ ] **Teslim.** 30–31 Ocak içinde yükle; 1 Şubat 2027 (UTC-11 gece yarısı) değişmez. Çıkış: gönderim onayı. **Kapı 3:** temel analizler ve metin oturmadıysa acele teslim yerine **1 Mart 2027 TACL** moduna geç. Sonraki takvim: hakem raporları 5 Mart, karar Nisan başı, final 7 Mayıs 2027.

### <span style="color:#6b7280">2.4 Wave 3 sonrası (v1.x)</span>

- [ ] **Kanıt gücünü artırma (F kararı, 12 Ara; Tülu "sonuçsuz" ve tek-aile zayıflığı için).** Daha fazla korpus (Dundee erişimi, MECO-TR); daha fazla aile/ölçek (OLMo-2 13B/32B, `Olmo-3-7B-Think`); MDE tabanlı (Kilit 2: δ = 0,30×10⁻³) güç hesabıyla yeni önceden kayıtlı replikasyon. Hiçbiri pre-3'te yapılmaz.
- [ ] **Hakem dayanıklılığı ekleri.** Kuyruk 5.0 (OLMo-2 sekiz sınır hücresi ve Tülu MECO-EN dört hücresi; yalnız hakem isterse, GPU/Modal F onayıyla); özel token maskeli yeniden koşu (yalnız hakem isterse, duyarlılık analizi); OneStop `go_past`.
- [ ] **TACL uzun versiyonu (7–10 sayfa).** Kapsam: `Olmo-3-7B-Think`, 13B/32B ölçek (OLMo-2 13B zinciri açık), MECO-TR, Dundee (erişim gelirse ek sağlamlık analizi; adaptör hazır, `data/raw/dundee/`; F kararı: Dundee için beklenmez, uğraşılmaz), katman bazlı içsel sinyaller, reçete bağımsızlığı. **9 ay kuralı kaynaktan doğrulandı (12 Ara; [notes/tacl-venue-rules.md](notes/tacl-venue-rules.md)):** ARR/ACL/EMNLP'ye gönderilen makale gönderimden 9 ay TACL'e uygun değil (yön ARR/ACL → TACL); CogSci → TACL yolunu tetiklemez (CogSci bildirileri arşivsel sayılmıyor); TACL'e gönderilene kadar ARR'ye gönderme. Sıra: CogSci → TACL → ARR/EMNLP veya CoNLL → Cognitive Science / JML; paralel AMLaP 2027 özeti.
- [ ] **TACL uzun versiyonu: kapsam kararı (F, 12 Ara).** Makale 1 çekirdeği + F1-T1 (sıfır-eğitim geri kazanım: $T^*$ ve SFT–DPO merging, 7B–8B) + F1-T2 (ek modeller: `Olmo-3-7B-Think`, 13B/32B; yalnız çıkarım) + F1-T3 (1B pilot, LoRA kurtarma; metinde yalnız "ön bulgu", yöntem iddiası yok; burs başvurusunun kanıtı olarak tekrarlanabilir kaydedilir). Tahmini GPU maliyeti ~$15–80 (yerel GPU ile F1-T3 $0); tavan $100–200. Her kademe F onayıyla ve önce kesin maliyet tablosuyla başlar; pre-3 bitmeden başlamaz.
- [ ] **Gelecek makale (Makale 2 tam hâli; F kararı, 12 Ara).** F1-M2a (7B–8B üç ailede LoRA kurtarma + λ taraması + olmes) yalnız akademik hesaplama bursu/kredisi bulunursa (F1-M2b, tam-parametre 7B–8B DPO, 12 Ara'da **elendi**: düşük güven/yüksek maliyet); GPU bütçe tavanından bağımsız ayrı karar. Burs programlarının güncel durumu doğrulanmadı.
- [ ] **Makale 2 (düzeltici müdahale).** **Karar 3A (F, 12 Ara):** tek kayıp + bileşen ablasyonu, 1B pilotla doğrulanır; GPU/Modal işi F onayı olmadan başlamaz. **3B (teşhis → iki reçete) saklı alternatif:** 1B pilotunda birleşik kayıp bir aileyi kurtarırken diğerinde bileşenler çatışırsa ya da λ taraması bütçeyi aşarsa dönülür. Ayrıntı: [notes/paper2-mitigation-plan.md](notes/paper2-mitigation-plan.md); DPO yeniden koşusu kaynak taraması: [notes/dpo-rerun-research.md](notes/dpo-rerun-research.md).
- [ ] **Açık sorular** ([wave2-findings.md](notes/wave2-findings.md) §8.3): Provo/`olmo3_7b` ters yönü (fold kaldıraç + farkların farkı); `go_past` ayrışmasının anlamı; SPR null'ı modaliteye mi metin türüne mi bağlı; kayıp büyüklüğü ile aşırı güven açığı ilişkisi; Natural Stories `random_slopes` kararsızlığının kök nedeni.
- [ ] **Mekan kontrolleri.** CMCL 2027 (COLING) ve CoNLL 2027 (ACL, Kyoto) çağrılarını Ocak 2027'de kontrol et; dergi kabulünde APC/EKUAL kontrolü (düşük öncelik).
- [ ] **Köprüler.** Türkçe morfem düzeyinde surprisal (F4), kayıplı bellek kısıtlı RL (F5), yaşa uygun dil (F3): ayrıntı arşivdeki §8.2.
  - Diğer köprüler (F kararı, 12 Ara; GPU maliyetleri **tahmindir**, yalnız kuyruk taraması ölçülmüştü: 25 hücre, 0,027 saf GPU-saat; Modal H100 $4,29/sa, A100 $2,69/sa; tavan $100–200): **F4** Türkçe morfem ~$5–20 (düşük güven), E'nin durumuna bağlı, ertelendi; **F5** kayıplı bellek GRPO ~$200–1000+ (düşük güven; DPO alternatifi ~$50–150): **ELENDİ** (12 Ara); **F3** yaşa uygun dil profilleme ~$2–15 (düşük güven), yalnız profilleme kuyrukta, GRPO aşaması **ELENDİ**; **F1-T1** ~$2–10, **F1-T2** ~$10–40, **F1-T3** $0 yerelde / ~$5–25 Modal, **F1-M2a** ~$150–400+, **F1-M2b** $340–690 / koşu (**ELENDİ**). Yerel GPU (RTX 5070 Ti, 12 GB) 1B LoRA ve ≤3B profilleme için yeterli; 7B bf16 sığmaz.

---

## 3. Araştırma Sorusu, Hipotezler ve Yöntem Kalkanı

**Araştırma sorusu.** SFT → DPO → RLVR aşamalarından hangisi LLM surprisal'ının insan okuma sürelerini tahmin gücünü (PPP / $\Delta\text{LogLik}$) bozuyor ya da iyileştiriyor, ve neden?

| Hipotez | İçerik |
|---|---|
| **H1** | Post-training PPP'yi düşürür (Kuribayashi vd. bulgusunun aşama düzeyinde tekrarı). |
| **H2** | Düşüşü belirli bir aşama sürükler (SFT mi, DPO mu, RLVR mı?). |
| **H3** | Düşüş entropi daralması / olasılık kalibrasyonu kaymasından gelir; veri sızıntısız *temperature scaling* ($T$) ile kısmen veya tamamen geri alınır. |

**Yorum matrisi (karar önceden kilitli):**

| Gözlenen örüntü | Yorum |
|---|---|
| PPP düşüyor ve $T$-ölçeklemesi kaybı geri alıyor | Kalibrasyon / entropi daralması; H1 + H3 |
| PPP düşüyor ve $T$-ölçeklemesi kaybı geri alamıyor | Göreli dilsel olasılık sıralaması yapısal değişti; H3 kısmen reddedilir, yapı analizi öne çıkar |
| Aşamalar ayrışıyor | Etki ödül/tercih optimizasyonuna izleniyor; H2 |
| Fark yok / karma | Genelleme tek tip değil; dürüstçe raporlanır |

Gözlenen: aşamalar ayrışıyor (H2) ve H3 aileye bağlı (OLMo-2 GECO ilk iki satır; OLMo-3 GECO ikinci satır).

**Deney değişmezleri.**
<details><summary>Deney değişmezleri (ayrıntı)</summary>

- Modeller: OLMo 2 7B ve Olmo 3 7B (Base → SFT → DPO → RLVR; 8 checkpoint, HF kimlikleri `config.py`'de kilitli); replikasyon: Tülu 3 8B (Llama-3.1 tabanı; reçete bağımsızlığı iddia edilmez). Tam `bf16`, kuantizasyon yok; birincil GPU Modal.
- `log_softmax` daima `float32`. Kayan pencere `max_len=2048, stride=512`, yalnız örtüşmeyen token olasılıkları. Alt-kelime → kelime birleştirmede boşluk ön eki tüm modellerde aynı kuralla (Kiegeland vd., ACL 2026); noktalama kelime surprisal'ına katılmaz.
- $H(P)$: ana ölçüt kelimenin ilk alt-token'ı, duyarlılık alt-token ortalaması.
- **`--prompt-mode raw`** tüm ailelerde tek tip (OLMo `BOS_TOKEN_ID = 100257`; Llama `128000`); `minimal_chat` yalnız Provo duyarlılık kontrolü.
- Korpuslar: Provo, GECO, MECO-EN (göz takibi), Natural Stories (SPR, ayrı raporlanır); replikasyon: OneStop Ordinary Reading (180 okur, 30 makale, küme birimi `b<batch>a<article_id>`). Dundee'siz. Sabit `log_freq` (`wordfreq`). Ana ölçüt `first_pass`; 0 ms (atlanan) dışlanır; atlama ayrı lojistik GLMM; MECO-EN `rt_go_past <= 0` → `NaN`.
- **PPP:** gözlem başına out-of-sample test log-olabilirlik farkı (M1 − M0, nats), metin gruplu $K$-katlı CV (GECO 500 kelimelik bloklar; MECO-EN $K$ = 12, diğerleri 10); M0: `word_len`, `log_freq`, konum, spillover, önceki kelimenin atlanması; M1: M0 + surprisal ($w_i$, $w_{i-1}$, $w_{i-2}$). Belirsizlik: küme bootstrap ($B$ = 2000, %95 GA), işaret çevirmeli permütasyon ($B$ = 5000), tohum 42.
- **$T^*$:** yalnız iç doğrulamada (nested CV) seçilir, dış katmanda değerlendirilir; Base'e de uygulanır. **$\Delta_{\text{matched}} = \text{PPP}(\text{Aşama}, T^*_{\text{Aşama}}) - \text{PPP}(\text{Base}, T^*_{\text{Base}})$.** $L_1 = \text{PPP}(\text{Base},1) - \text{PPP}(\text{Aşama},1)$; $L_m = \text{PPP}(\text{Base},T^*_{\text{Base}}) - \text{PPP}(\text{Aşama},T^*_{\text{Aşama}})$; **$\text{Recovery}_{\text{matched}} = 1 - L_m/L_1$**; $L_1 > 0$ değilse `NaN`; küçük $L_1$'de patlar, yorumlanmaz. $T_{\text{eq}}$: Base'in PPL'si her aşamanın $T{=}1$ PPL'sine iki yönden eşitlenir.
- **Birincil doğrulayıcı test:** $C = \overline{\text{PPP}}(\text{DPO}, \text{RLVR}) - \text{PPP}(\text{SFT})$ (yalnız görülmemiş hücreler, üç kol, Holm); keşif verisindeki aynı kontrast ayrıca "keşif tahmini" olarak raporlanır (çifte kullanım yok). 24 hücre Base kontrastı keşifsel (BH-FDR + Holm).
- **Çift kör hijyen:** çıktı, figür, manifest ve makale taslakları anonim; yazar adı, kurum, kullanıcı adı veya kişisel yol yok.

</details>

---

## <span style="color:#0d9488">4. Önceden Kilitli Replikasyon (10–12 Ara 2026 kararları, F)</span>

<span style="color:#0d9488">**Ön kayıt kanıtı.**</span> Kilit 1 `a7fce07` (keşif $\theta_{33}$ ek satırı `eeedf9e`, ek not `53059e0`), Kilit 2 `b4e3dab`; hepsi replikasyon PPP'si hesaplanmadan önce commit'lendi. Aşağıdaki **Kilit 1** ve **Kilit 2** blokları, arşivdeki §4.3 madde 1'den kelimesi kelimesine taşındı; sonradan değiştirilmez. İçlerindeki `§` atıfları (ör. §1.4) 12 Ara 2026 öncesi numaralamaya aittir ve arşivdeki dosyaya bakar. Kilitlerden önce, veri görülmeden yazılan doğrulayıcı test tasarımı (kontrast, başarı ölçütü, eş koşullar; `378ec22`, 10 Ara 2026) ve replikasyon iş maddeleri arşivdeki §4.3 madde 2–6'da tam metniyle durur. **Güncelleme (12 Ara 2026):** aşağıdaki "Replikasyon sonucu" bloğunda geçen "Tülu sıcaklık koşusu sürüyor" ifadesi kilit sonrası kayıt anına aittir; Tülu sıcaklık koşusu 12 Ara'da tamamlandı, sonuçlar [wave2-findings.md](notes/wave2-findings.md) §9.4'te.


<span style="color:#0d9488">**Kilit 1 ve Kilit 2 (kelimesi kelimesine).**</span>

<details><summary>🔒 Kilit 1 — birincil replikasyon hipotezi (2026-12-10; F onayı)</summary>

   - **Kilit 1 — birincil replikasyon hipotezi (2026-12-10; F onayı).**
     - **Kilit kuralları.**
       - Bu madde, replikasyon verisinden (Tülu 3 8B çıkarımı; OneStop) hiçbir PPP hesaplanmadan önce commit'lenmiştir.
       - Sonradan değiştirilmez. Değişiklik gerekirse ayrı, tarihli ve gerekçeli bir **sapma notu** eklenir.
       - Analiz kodu ve temizlik eşikleri bu commit'in hash'iyle dondurulur.
     - **Tasarım türü ve kapsam.**
       - Tür: *genelleme replikasyonu*. Modeller ve korpuslar yeni olduğu için yakın (*close*) replikasyon sayılmaz (LeBel vd., 2018; Brandt vd., 2014).
       - Veri: mevcut ve sabit veri kullanılır. Yeni veri toplanmaz, dolayısıyla bir durdurma kuralı yoktur.
       - Raporlama: tüm kollar, korpuslar ve sonuçlar, sonuç ne olursa olsun raporlanır.
     - **Bağımlı değişken.**
       - Ölçüt: göz takibi `first_pass` PPP. PPP, metin/makale gruplu 10 katlı CV'de gözlem başına test log-olabilirlik farkıdır (M1 − M0, nats).
       - Model, kovaryatlar ve temizlik kuralları Wave 2 birincil protokolüyle aynıdır (§1.4).
     - **OneStop kuralları.**
       - Yalnız Ordinary Reading alt korpusu (180 okur) ve yalnız ilk okuma kullanılır.
       - CV ve küme birimi `article_id`'dir.
       - Zorluk düzeyi (`is_advanced`) M0 ve M1'e sabit etki olarak girer.
       - Alt örnekleme yapılmaz.
     - **Kontrast.**
       - Tanım: her kol ve korpus için $C = \tfrac12(\text{PPP}_{\text{DPO}} + \text{PPP}_{\text{RLVR}}) - \text{PPP}_{\text{SFT}}$. Kayıp $L = -C$ olarak tanımlanır.
       - Hesap: dört aşamada ortak olan ve `row_uid` ile hizalanmış gözlemler üzerinden yapılır.
       - Belirsizlik: küme bootstrap %95 GA ($B = 2000$), işaret çevirmeli permütasyonla $p$ ($B = 5000$), `seed = 42`. Korpus SE'si bootstrap dağılımının standart sapmasıdır.
     - **Doğrulama kolları** (yalnız görülmemiş hücreler):
       - **(a)** `olmo2_7b` × OneStop
       - **(b)** `olmo3_7b` × OneStop
       - **(c)** `tulu3_8b` × {Provo, GECO, MECO-EN, OneStop}. Korpus başına $C$ hesaplanır, sonra rastgele etkili meta-analizle birleştirilir:
         - τ² Paule–Mandel ile tahmin edilir.
         - GA ve $p$ Hartung–Knapp yöntemiyle, $df = k - 1$ ve $q^* = \max(1, q)$ düzeltmesiyle hesaplanır (IntHout vd., 2014; Röver vd., 2015).
         - Duyarlılık için sabit etki tahmini de raporlanır.
         - Bootstrap SE'leri bilinen çalışma-içi varyans kabul edilir.
         - Analize giren korpus sayısı $k < 3$ ise kol (c) yalnız betimsel raporlanır.
         - $k = 4$ iken τ² ve heterojenlik belirsizdir; tahmin aralığı yorumlanmaz.
     - **Kollar arası bağımlılık.** (a) ve (b) aynı OneStop metinlerini ve okurlarını paylaşır; kol (c) de OneStop'u içerir. Bu nedenle kolların başarıları bağımsız kanıt sayılmaz. Holm keyfi bağımlılık altında da aile bazında hata oranını korur (Holm, 1979).
     - **H-R1 (birincil): her kolda $C < 0$.** Test iki yönlüdür, α = .05; üç kolun $p$ değerleri Holm ile düzeltilir. Her kol üç sonuçtan birine ayrılır:
       - **Replike etti:** $C < 0$ ve Holm düzeltmeli $p < .05$.
       - **Replike etmedi** (*small telescopes*, Simonsohn 2015): kaybın %95 GA üst sınırı $\theta_{33}$'ün altında, yani etki keşif tasarımının %33 güçle saptayabileceği büyüklükten anlamlı biçimde küçük.
         - Tanım: $\theta_{33} = 1.52 \times SE_{\text{keşif}}$.
         - $SE_{\text{keşif}}$: aynı $C$ kontrastının keşif verisindeki (OLMo-2/3 × Provo, GECO, MECO-EN; $k = 6$) rastgele etkili meta-tahmininin SE'si.
         - Bu değer replikasyon verisi görülmeden, yalnız keşif verisinden (Görev 12 Adım 6) hesaplanır ve bu maddeye tarihli bir ek satırla yazılır.
       - **Belirsiz:** ne replike etti ne de replike etmedi.
       - Anlamlı bir pozitif $C$ çıkarsa "replike etmedi (ters yön)" olarak raporlanır.
     - **H-R2 (eş koşul): her kolda $\tfrac12(\text{PPP}_{\text{DPO}} + \text{PPP}_{\text{RLVR}}) - \text{PPP}_{\text{Base}} < 0$.**
       - İki yönlü %95 GA ile raporlanır.
       - H-R1'i geçen bir kolda bu GA tamamen > 0 ise sonuç "SFT'ye göre kayıp var, Base'e göre yok" diye nitelenir.
     - **H-R3 (eş koşul): SFT − Base nötr (TOST; Lakens, 2017; Lakens, Scheel ve Isager, 2018).**
       - Mutlak sınır: $\Delta = 0.13 \times 10^{-3}$ nats/gözlem.
         - Türetim: keşifte GECO ve Provo Base PPP'lerinin ortalamasının %5'i; (2.64 + 2.65 + 2.15 + 3.09) / 4 × 0.05.
         - Gerekçe: keşifteki en küçük anlamlı kayıptan (0.16 × 10⁻³, yaklaşık %7) daha küçük; böylece "nötr", "zararlı"dan açıkça ayrılır.
       - Karar kuralları:
         - %90 GA tamamen $\pm\Delta$ içindeyse **nötr**.
         - %95 GA 0'ı dışlıyorsa **nötr değil**.
         - Diğer durumlarda **belirsiz**. Özellikle SE ≥ Δ ise sonuç belirsizdir.
       - Raporlama: kol (c)'de korpus başına yapılır.
     - **İkincil (büyüklük; başarı kararını değiştirmez).**
       - Korpus başına göreli kayıp $L / \text{PPP}_{\text{Base}}$ (%) raporlanır. Kol (c)'de bu oranlar aynı ağırlıklarla birleştirilir.
       - Replikasyon tahmini, keşif tahmininin %95 GA'sıyla örtüşme açısından karşılaştırılır.
     - **Duyarlılık beyanı.** Her kol için %80 güçte saptanabilir en küçük kayıp ($\approx 2.8 \times SE$) raporlanır.
     - **Karar (2×2).**
       - Eksen 1: Tülu kolu (c) "replike etti" mi?
       - Eksen 2: OneStop kollarından (a, b) en az biri "replike etti" mi? Bu birleşim bağımsız iki kanıt sayılmaz.
       - Bu iki cevap madde 2'deki 2×2 matristen önceden tanımlı yorumu seçer.
       - "Belirsiz" kollar matriste "yok" sayılmaz; ayrıca "belirsiz" olarak raporlanır.
       - Sonuç, makalede keşiften ayrı bir katman olarak raporlanır.
     - **Hariç tutma ve sapma kuralları.**
       - Bir hücrede başarısız fold olursa yalnız ortak satırlar kullanılır ve düşen satır sayısı raporlanır.
       - Bir korpus yalnız teknik nedenle (veri erişimi, bellek) koşulamazsa:
         - bu karar, o kolun herhangi bir PPP'si görülmeden önce tarihli sapma notu olarak yazılır;
         - kol (c) kalan korpuslarla yürütülür ($k < 3$ kuralı geçerlidir).
       - Natural Stories (SPR) Tülu için koşulur ama doğrulayıcı teste girmez; keşifsel olarak raporlanır.
     - **Açıklama notu 1 (2026-12-10; replikasyon PPP'si hesaplanmadan önce).** OneStop'ta `article_id` yalnız kendi grubu (`article_batch`) içinde tekildir; tek başına 30 makaleyi 10 kümeye indirir. Bu kilitteki "`article_id`" makale kimliği anlamında `b<batch>a<article_id>` anahtarıyla uygulanır (30 makale); `text_id` = `b<batch>a<article_id>__<paragraph_id>__<level>`. Ayrıca baskın kelime dizisinden farklı bölünmüş 123 okur-paragraf okuması (%1,3) teknik nedenle dışlanır (`replication_manifest.json`). Hipotez, test ve karar kuralları değişmez.
     - **Ek satır: $\theta_{33}$ (2026-12-11; replikasyon PPP'si hesaplanmadan önce).** Keşif verisinden (OLMo-2/3 × Provo, GECO, MECO-EN; $k = 6$) rastgele etkili meta-tahmin: $\hat C = -1.96 \times 10^{-4}$, $SE_{\text{keşif}} = 6.77 \times 10^{-5}$ nats/gözlem; buradan $\theta_{33} = 1.52 \times SE_{\text{keşif}} = 1.03 \times 10^{-4}$. Kaynak: `outputs/contrasts/discovery_theta33.json` (`run_contrasts.py --mode discovery`). Değer bu tarihten sonra değiştirilmez.

</details>
<details><summary>🔒 Kilit 2 — ikincil (mekanizma) replikasyon hipotezi (2026-12-12; F onayı)</summary>

   - **Kilit 2 — ikincil (mekanizma) replikasyon hipotezi (2026-12-12; F onayı).**
     - **Kilit kuralları.** Kilit 1 ile aynı: replikasyon verisinden (Tülu 3 8B; OneStop) hiçbir PPP hesaplanmadan önce commit'lenir; sonradan değiştirilmez, gerekirse tarihli sapma notu eklenir.
     - **Keşif dayanağı (H3, kesin, 12 Ara 2026).** Ölçüt $\Delta_{\text{matched}} = \text{PPP}(S, T^*_S) - \text{PPP}(\text{Base}, T^*_{\text{Base}})$ (iç-CV $T^*$; eşleştirilmiş küme bootstrap %95 GA, $B=2000$; işaret çevirmeli $p$, $B=5000$; `seed = 42`).
       - OLMo-3 GECO: DPO $-0{,}60\times10^{-3}$ [$-0{,}84$; $-0{,}36$], RLVR $-0{,}60\times10^{-3}$ [$-0{,}83$; $-0{,}35$], ikisi de $p = 0{,}0002$ → sıcaklıkla giderilemeyen artık.
       - OLMo-2 GECO: DPO $\approx 0$ ($p = 0{,}96$), RLVR $\approx 0$ ($p = 0{,}87$); Recovery_matched 0,97 / 0,92 → kayıp sıcaklıkla kapanıyor.
       - Diğer göz takibi hücrelerinde H1 kaybı küçük/anlamsız; OLMo-2 MECO-EN'de $T^*$ ızgara ucunda (4.0, alt sınır).
     - **Hipotez (H3-R).** Tülu 3 8B'nin tercih/ödül aşamalarındaki (DPO, RLVR) PPP kaybı ağırlıkla **kalibrasyon kaynaklıdır**: aşama başına sıcaklık eşlendiğinde kayıp kapanır. Gerekçe (veriden önce): OLMo-2 Instruct ile Tülu 3 aynı post-training reçetesini paylaşır; keşifte bu reçeteli aile (OLMo-2) kalibrasyon örüntüsü, farklı reçeteli aile (OLMo-3) yapısal artık gösterdi. Hipotez, mekanizmanın aileye değil reçeteye bağlı olduğunu öngörür.
     - **Ölçüt.** Korpus başına $C_{\text{matched}} = \tfrac12(\Delta_{\text{matched}}^{\text{DPO}} + \Delta_{\text{matched}}^{\text{RLVR}})$; `row_uid` ile hizalı ortak gözlemler; Kilit 1 ile aynı bootstrap/permütasyon; {Provo, GECO, MECO-EN, OneStop} rastgele etkili meta-analizle birleştirilir ($\bar C_{\text{matched}}$).
     - **Eşik.** $\delta = 0{,}30\times10^{-3}$ nats (OLMo-3 GECO artığının yarısı).
     - **Karar.**
       - **Doğrulandı (kalibrasyon):** $\bar C_{\text{matched}}$ %95 GA alt sınırı $> -\delta$ (OLMo-3 büyüklüğünde bir artık dışlanır).
       - **Yanlışlandı (yapısal artık):** %95 GA üst sınırı $< 0$.
       - **Belirsiz:** diğer durumlar.
     - **Ön koşul / tanımsız durum.** Kilit 1 kontrastında Tülu için H1 kaybı yoksa (meta $\bar L$ %95 GA alt sınırı $\le 0$), H3-R test edilemez; "tanımsız" raporlanır, yorum yapılmaz.
     - **Sınır kuralı.** Bir hücrede $T^*$ ızgara ucunda kalırsa kuyruk taraması yapılır (Modal maliyeti F onayıyla); yapılamazsa hücre "alt sınır" etiketiyle raporlanır ve meta-analizden duyarlılık analiziyle çıkarılır.
     - **Raporlama.** Tüm korpuslar ve sonuç ne olursa olsun raporlanır; Recovery_matched betimleyicidir (küçük $L_1$'de kararsız).

</details>

**Doğrulayıcı test, 2×2 karar matrisi ve replikasyon sonucu (arşivdeki §4.3 madde 2'den taşındı).**

<details><summary>2×2 karar matrisi (yeni aile × yeni korpus)</summary>

   - **2×2 karar matrisi (yeni aile × yeni korpus):**

     | Tülu 3 kolu | OneStop kolları | Önceden tanımlı yorum |
     |---|---|---|
     | Var | Var | Etki ön eğitime ve yeni göz takibi korpusuna genelleniyor |
     | Var | Yok | Etki farklı ön eğitime genelleniyor; okuma rejimine / metin türüne (kısa haber paragrafı + anlama sorusu) duyarlı |
     | Yok | Var | Etki yeni korpusa genelleniyor; OLMo ile Llama-3.1 ön eğitim/tokenizer farklarına duyarlı |
     | Yok | Yok | Replikasyon başarısız; keşif bulgusu OLMo × keşif korpuslarıyla sınırlı olarak raporlanır |

   - Kısmi sonuç "başarısız replikasyon" değil, önceden tanımlanmış bir **sınır koşulu** olarak raporlanır.
   - Keşif verisindeki aynı kontrast "keşif tahmini" olarak ayrıca raporlanır.
   - 24 hücre bazlı Base kontrastı **keşifsel** olarak BH-FDR ile raporlanır.

</details>
<details><summary>Replikasyon sonucu (2026-12-12): OneStop kolları Var, Tülu 3 kolu Belirsiz, Kilit 2 tanımsız; ayrıntı için aç</summary>

   - **Replikasyon sonucu (2026-12-12; Görev 17 Adım 1–2; yukarıdaki kilit metinleri değiştirilmedi).** Kaynak: `outputs/replication/lme_cv/summary_primary.csv` (Tülu 3 × 5 korpus, 20 hücre), `outputs/replication/lme_cv/olmo_onestop/summary_primary.csv` (OLMo-2/3 × OneStop, 8 hücre), `outputs/replication/contrasts/confirmatory_test.csv`. Birim: $10^{-3}$ nat/gözlem.
     - **Yöntem notu.** 28 hücrenin tümünde `n_failed_folds = 0` ve `n_singular_folds = 0`; üç kolda `n_dropped_rows = 0`. `run_lme_cv.py` özet CSV'yi koşu başına baştan yazdığı için iki koşu ayrı `--out-dir`'e yazıldı (`lme_cv/` ve `lme_cv/olmo_onestop/`); Julia `runs` dizini ortaktır (`lme_cv/runs`).
     - **Doğrulayıcı test** ($C = \overline{\text{PPP}}(\text{DPO},\text{RLVR}) - \text{PPP}(\text{SFT})$; $C < 0$ kayıp):

       | Kol | $C$ | %95 GA | $p_{\text{Holm}}$ | Göreli kayıp (% Base PPP) | Sonuç |
       |---|---|---|---|---|---|
       | (a) OLMo-2 × OneStop | $-0{,}228$ | [$-0{,}331$; $-0{,}123$] | 0,0008 | %8,8 | **replike etti** |
       | (b) Olmo-3 × OneStop | $-0{,}137$ | [$-0{,}199$; $-0{,}075$] | 0,0006 | %5,4 | **replike etti** |
       | (c) Tülu 3 × {Provo, GECO, MECO-EN, OneStop} meta | $-0{,}331$ | [$-0{,}717$; $+0{,}055$] | 0,072 | yorumlanmaz (MECO-EN'de Base PPP ≈ 0) | **belirsiz** |

     - **Kol (c) ayrıntısı.** Rastgele etkili meta (Paule–Mandel $\hat\tau^2 = 4{,}9\times10^{-8}$ nat²; Hartung–Knapp, $df = 3$); sabit etki duyarlılık $-0{,}319$ [$-0{,}391$; $-0{,}247$]. *Small telescopes* "replike etmedi" ölçütü de sağlanmadı: kayıp GA'sının üst sınırı $\theta_{33} = 0{,}103$'ün altında değil. $\text{MDE}_{80} = 0{,}34$. Korpus başına betimleyici $C$ (özet CSV'deki PPP'lerden): Provo $-0{,}272$, GECO $-0{,}668$, MECO-EN $-0{,}099$, OneStop $-0{,}241$; dördünde de yön negatif. MECO-EN'de Tülu Base PPP ≈ 0 olduğundan göreli kayıp yorumlanmaz. Natural Stories (SPR) doğrulayıcı teste girmez, keşifsel: Tülu PPP Base 0,985 / SFT 0,889 / DPO 0,898 / RLVR 0,889 ($C \approx +0{,}004$).
     - **Eş koşullar.**
       - H-R2 (ort(DPO, RLVR) − Base): Tülu 3 $-0{,}303$ [$-0{,}498$; $-0{,}108$] (Base'e göre de kayıp). OLMo-2 × OneStop $-0{,}162$ [$-0{,}405$; $+0{,}108$] ve Olmo-3 × OneStop $+0{,}068$ [$-0{,}243$; $+0{,}469$]: SFT'ye göre kayıp var, Base'e göre belirsiz (Kilit 1 H-R2 kuralı).
       - H-R3 (SFT − Base, TOST): her kolda belirsiz (güç yetersiz). "SFT nötr" denemez; "SFT'de saptanabilir kayıp yok" denir.
     - **2×2 karar:** OneStop kolları Var, Tülu 3 kolu Belirsiz (belirsiz "Yok" sayılmaz; ayrıca raporlanır). Yorum: etki yeni bir göz takibi korpusuna genelleniyor; farklı ön eğitime (Llama-3.1) genellenmesi belirsiz ($k = 4$, Hartung–Knapp, düşük güç).
     - **Kilit 2 (H3-R) durumu: tanımsız.** Ön koşul sağlanmadı: Tülu meta kaybı $\bar L = -C$ için %95 GA alt sınırı $-0{,}055 \le 0$. Kilit kuralı gereği H3-R test edilmez ve yorumlanmaz. Tülu sıcaklık koşusu (Görev 17 Adım 3) sürüyor; sonuçları yalnız betimleyici raporlanacak.
     - **Makale yazımında ele alınacak hakem riskleri** (F kararı, 12 Ara 2026): [wave2-findings.md](notes/wave2-findings.md) §8.4.

</details>

---

## <span style="color:#db2777">5. Kararlar ve Açık Kararlar</span>

Tam kayıt ve gerekçeler: [project-status.md](notes/project-status.md) §8.

<span style="color:#16a34a">**Alınan kararlar (tarih · karar).**</span>
<details><summary>Alınan kararlar (tarih · karar)</summary>

- 10 Ara · Dundee'siz devam; çerçeve göz takibine sınırlı ve CogSci uyumlu; birincil test ort(DPO, RLVR) − SFT; önceden kilitli replikasyon (Tülu 3 8B + OneStop), iki aşamalı kilit.
- 11 Ara · Birincil H3 ölçütü $\Delta_{\text{matched}}$; sınır hücreleri için sabit üst sınırlı (4.0) kuyruk taraması; ek çıktı kimlikleri için tam softmax, yeniden normalizasyon yok.
- 12 Ara · Başlık: *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*.
- 12 Ara · $\text{Recovery}_{\text{matched}}$ tanımı onaylandı; H3 kesinleşti (aileye bağlı); Kilit 2 onaylandı ve kilitlendi (`b4e3dab`).
- 12 Ara · Kuyruk 5.0'a uzatılmaz; sekiz sınır hücresi "alt sınır (ızgara üst ucu 4.0)" olarak raporlanır.
- 12 Ara · Özel token maskeleme + yeniden koşu yapılmaz (sınırlılık notu; hakem isterse v1.x).
- 12 Ara · Tülu kolu ana metinde kilitli HK hükmü ("belirsiz") + 4 korpus forest plot + aynı cümlede FE.
- 12 Ara · Hakem riskleri (beş, sonra altıncı eklendi) makalede açıkça ele alınır ([wave2-findings.md](notes/wave2-findings.md) §8.4).
- 12 Ara · Faz yapısı: Wave 2 kapanışı → Wave pre-3 → Wave 3 → v1.x; tarihler erkene çekildi, kesin tarihler F'de.
- 12 Ara · LaTeX derlemesi yerel texlive + latexmk.
- 12 Ara · Makale 2: karar 3A (3B saklı alternatif).
- 12 Ara · Tülu H3 sonuçları betimleyici raporlanır (Kilit 2 tanımsız); "reçete hipotezi destekleniyor" ya da "Tülu OLMo-2 gibi kalibrasyon" denmez. Tülu sunumu ana metinde 1–2 cümle, 12 hücreli tablo ekte.
- 12 Ara · Tülu MECO-EN sınır hücreleri kuyruksuz "alt sınır (ızgara üst ucu 4.0)"; P8'deki "Tülu H3 sınır hücreleri" açık kararı kapandı.
- 12 Ara · Çoklu karşılaştırma: Tülu 12 hücre ve keşif 24 hücre ayrı aile (P1).
- 12 Ara · SFT-referanslı eşleştirilmiş $\Delta$ keşifsel ek olarak P1/P3'e eklenir (altıncı hakem riski: referans seçimi).
- 12 Ara · OLMo-2/3 × OneStop sıcaklık koşusu Wave pre-3'te yapılır (P10).
- 12 Ara · Geçici (P10/P1 sonrası yeniden bakılır): abstract'ta "SFT'de kayıp yok" iddiası "iki OLMo ailesinde" diye daraltılır; Tülu OneStop SFT artığı (−0,265) sınırlılık bölümünde açık cümleyle yazılır. OLMo×OneStop'ta da SFT artığı çıkarsa abstract değişir.
- 12 Ara · Metin örnekleri ve göreli etki büyüklüğü Wave pre-3'te yapılır (P11).
- 12 Ara · GPU bütçe tavanı: tüm Makale 2 / köprü işi için ~$100–200 (F). Tam-parametre 7B–8B DPO ($340–690/koşu) bütçe dışı.
- 12 Ara · Dundee için beklenmez; Makale 1'de tek cümle sınırlılık notu, v1.x/TACL'de erişim gelirse ek sağlamlık.
- Süreç · Görev 19 ve final review'dan sonra `main`'e PR (Wave 2 kodu ve dokümanları tamam; PR #1 merge edildi); merge kararı F'nin; onaysız GPU/Modal işi başlamaz.

</details>

<span style="color:#db2777">**Açık kararlar.**</span>
- Resmi CogSci stil dosyası (F koyar, P7).
- Wave pre-3 ve Wave 3 kesin tarihleri (F).
- Makale 2: 3A ile 3B arasındaki dönüş koşulları 1B pilotunda netleşir.

---

## 6. Literatür Taraması ve İlgili Çalışmalar

*Alan: hesaplamalı psikodilbilim × LLM post-training. Temel tartışma: "LLM'ler insan dil işlemlemesinin modeli olabilir mi?"*

<details><summary>Doğrudan öncüller</summary>

**Doğrudan öncüller**
- **Kuribayashi, Oseki & Baldwin** — *Psychometric Predictive Power of Large Language Models* (NAACL Findings 2024).
  - Instruction-tuned modeller okuma davranışını base modellerden sıklıkla daha kötü tahmin ediyor. F1'in çıkış noktası.
- **Aw vd.** — *Instruction-tuning Aligns LLMs to the Human Brain* (COLM 2024).
  - Instruction tuning beyin uyumunu artırıyor, ama okuma süresi uyumunu genelde artırmıyor.
- **Aoyama & Wilcox** — *Language Models Grow Less Humanlike beyond Phase Transition* (ACL 2025).
  - PPP ön eğitimde bir eşikten sonra bozuluyor; post-training'e bakmıyor.
- **Binz vd.** — *Post-training makes large language models less human-like* ([arXiv:2605.07632v2](https://arxiv.org/abs/2605.07632), 25 Mayıs 2026; tam metin okundu).
  - Post-training'i yalnız amaca göre (Instruct / Reasoning / Vision) gruplayıp base ile kıyaslıyor; SFT / DPO / RLVR ayrı ölçülmemiş.
  - Ölçüler PSYCH-201 üzerinde NLL, Cohen's d ve seçim doğruluğu. Okuma süresi / göz izleme korpusu, $\Delta\text{LogLik}$ ve PPP yok; okuma süresi yalnız Discussion'da atıf olarak geçiyor.
  - Modeller Qwen2–3.5, Llama3.X ve Olmo3.X (Base/Instruct/Think). OLMo 2, Tülu ve ara aşama checkpoint'i yok.
  - Deneysel çakışma yok, tehdit düşük. Ama genel iddia ("post-training insan-benzerliğini düşürür") paralel. Bu yüzden giriş ve tartışmada konumlandır, katkıyı "aşama bazlı + okuma süresi PPP" diye daralt.

</details>

<details><summary>Neden bozulma olabilir (mekanizma adayları)</summary>

**Neden bozulma olabilir (mekanizma adayları)**
- **Oh & Schuler** — *Why Does Surprisal From Larger Transformer-Based LMs Provide a Poorer Fit to Human Reading Times?* (TACL 2023).
  - Wave 2 bağlantısı: PPL–PPP ayrışmasının ön eğitimdeki tamamlayıcısı.
- **Oh & Linzen** — *To model human linguistic prediction, make LLMs less superhuman* (arXiv 2510.05141v2, *Trends in Cognitive Sciences* kabulü).
  - Görüş/derleme makalesi. Post-training'i ayrıştırmıyor; ön eğitim ölçeği, bellek ve kalibrasyon üzerine (Pythia, Llama 3; Natural Stories, Dundee).
  - Rakip değil, tamamlayıcı çerçeve; tehdit düşük.
- **Liu, Škrjanec & Demberg** — *Temperature scaling* ve okuma süresi uyumu (ACL 2024).
- *LLM Probability Concentration: How Alignment Shrinks the Generative Horizon* (arXiv 2506.17871).
  - Hizalama olasılık dağılımını daraltıyor; H3 için doğrudan dayanak.
- **Chai, Zhang & Warstadt** — *An Information-Theoretic Study of RLHF-Induced Uniformity in LLM Outputs* (CoNLL 2026, s. 707–721; künye doğrulandı).
  - RLHF'nin çıktıların bilgi akışını tekdüzeleştirdiğini gösteriyor.

</details>

<details><summary>Hizalama ve davranışsal sadakat</summary>

**Hizalama ve davranışsal sadakat**
- *Alignment Makes Language Models Normative, Not Descriptive* (arXiv 2603.17218).
  - Hizalama davranışsal sadakati bozuyor; ama kanıt görüşler ve yargılardan geliyor. F1 aynı soruyu dil işlemlemede soruyor.
- **Zaghouani** — *Toward Cognitive Alignment in LLMs: Integrating Linguistic Theory and Human Data* (CMCL 2026, s. 347–358; künye doğrulandı).

</details>

<details><summary>Replikasyon modelleri ve verisi (10 Ara 2026)</summary>

**Replikasyon modelleri ve verisi (10 Ara 2026)**
- **Lambert vd.** — *Tülu 3: Pushing Frontiers in Open Language Model Post-Training* ([arXiv 2411.15124](https://arxiv.org/abs/2411.15124)).
  - Replikasyon zincirinin (Llama-3.1-Tulu-3-8B SFT / DPO / RLVR) reçetesi.
- **Berzak vd.** — *OneStop: A 360-Participant English Eye Tracking Dataset with Different Reading Regimes* (*Scientific Data* 2025).
  - Replikasyon korpusu ([OSF](https://osf.io/2prdq)).

</details>

<details><summary>Yöntem için okunmalı</summary>

**Yöntem için okunmalı**
- **Kiegeland vd.** — *On the Proper Treatment of Units in Surprisal Theory* (ACL 2026).
  - Tokenizer birimleri ile kelime birimlerinin ayrıştırılması.
- *The Depth of a Prediction* (arXiv 2611.25970) ve **Tsipidi vd.** *Probing for Reading Times* (ACL 2026).
  - Surprisal dışındaki iç model sinyalleri.
- **Kiegeland vd.** — *Reverse-Engineering the Reader* (arXiv 2410.13086).
- **Hayakawa & Saggion** — *Reader Proficiency Shapes Layer-wise Surprisal Profiles* (arXiv 2609.37688).
  - OLMo 2 dahil 12 model, MECO L2; yalnız base modeller, post-training yok.
  - Veri ve model açısından komşu, yöntem farklı.

</details>

