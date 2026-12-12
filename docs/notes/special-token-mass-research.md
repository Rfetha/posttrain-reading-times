# Tülu 3 eklenmiş özel token'lar (128256–128263): maskeleme + yeniden normalizasyon gerekir mi?

> Tarih: 11 Aralık 2026. Etiketler: **[KAYNAK]** birincil kaynaktan doğrudan okundu; **[PROJE]** bu projenin kendi ölçümü (yeniden ölçülmedi); **[ÇIKARIM]** bu notun kendi çıkarımı.

## 1. Soru

Tülu 3 8B SFT/DPO/RLVR checkpoint'leri Base'e (Llama-3.1-8B, logit boyutu 128256) göre 8 ek id (128256–128263) taşıyor; yani aşamalar arasında softmax desteği değişiyor. Bu 8 id'nin olasılık kütlesi çıkarılıp kalan dağılım yeniden normalize edilmeli mi, yoksa tam softmax kullanılmaya devam mı edilmeli? CogSci 2027 (sonra TACL) için savunulabilir seçim hangisi?

## 2. Kısa cevap

- **Öneri: yeniden normalizasyon yapma, tam softmax ile devam et (mevcut 10 Aralık kararı korunur).** Ek id'lerin kütlesinin üst sınırı bile ΔLogLik'te TOST sınırının (0.13×10⁻³) yaklaşık %1'i kadar bir değişim üretir (§5, [ÇIKARIM]); ortalama kütleyle bu bin kat daha küçüktür.
- Gerekçe: (i) 8 id'nin yalnızca biri gerçek bir token'dır (`<pad>`, 128256); 128257–128263 `pad_to_multiple_of=8` ile eklenmiş boş satırlardır (§4.2); (ii) incelenen psikodilbilim literatüründe özel token maskeleme ya da yeniden normalizasyon uygulayan/öneren bir metin bulunmadı (§4.1); (iii) maske-ve-yeniden-normalize doğru bir "desteği eşitleme" hamlesidir ama etkisi ölçüm gürültüsünün çok altındadır.
- Savunmayı sağlamlaştırmak için makalede tek cümlelik açıklama + isteğe bağlı bir duyarlılık analizi (~1 GPU-saat) yeterlidir (§7). Hakem özellikle "destek farkı" sorarsa maskeli yeniden koşu en ucuz yanıttır.

## 3. Şu an ne hesaplanıyor

- `src/posttrain_rt/inference.py:135`: `log_probs = F.log_softmax(chunk / temp, dim=-1)`; `chunk` float32'ye çevrilmiş tam logit satırı (`chunk.to(dtype=torch.float32)`, satır 130–131). Yani softmax modelin tüm çıktı boyutu üzerinden alınır (Base: 128256, post-trained: 128264). Maskeleme yok. [KAYNAK: repo]
- Token surprisal'ı `-log_probs[ar, chunk_targets] / LN2` (satır 136), yani bit. Entropi aynı `log_probs` üzerinden tam dağılımla hesaplanır (satır 137–139); özel token kütlesi entropiye de aynı ölçüde (ihmal edilebilir) girer. [KAYNAK: repo]
- `inference.py:390`: bf16/fp16 doğruluk denetimi de aynı tam `log_softmax`'ı kullanır. [KAYNAK: repo]

## 4. Bulgular

### 4.1 Psikodilbilim literatürü özel token'ları nasıl ele alıyor

Okunan metinler (arXiv PDF'lerinin metni çıkarıldı, anahtar sözcük taraması yapıldı):

| Kaynak | Özel token / destek farkı hakkında ne diyor |
|---|---|
| Pimentel & Meister (2024), arXiv 2406.14561, "How to Compute the Probability of a Word" | Konu alt-kelime→kelime olasılığı ve beginning-of-word işaretleyen tokenizer'lar. `special token`, `renormal*`, `EOS` taraması sıfır sonuç verdi: özel token maskelemeyi ne öneriyor ne tartışıyor. [KAYNAK; negatif bulgu = tarama sonucu, metnin tamamı satır satır okunmadı] |
| Oh & Schuler (2024), arXiv 2406.10851, "Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound…" | Örnek uzayını $\Omega=\{x_{1..n}: x_1\in V_B, x_{2..n}\in V_I\}$ olarak tanımlar (§2.1) ve kelime olasılıklarının $P(\Omega)=1$'i bozabileceğini gösterir. Düzeltme boşluk-sonlu çözümleme; özel token maskesi yok. [KAYNAK §2.1] |
| Giulianelli vd. (2024), arXiv 2410.02691, "On the Proper Treatment of Tokenization in Psycholinguistics" | Olasılık $\Sigma\cup\{\text{EOS}\}$ üzerinde tanımlanır; "EOS ∉ Σ" (metin satır 464–471) ve odak alanlarda EOS'un stimulus'a dahil edilemeyeceği vurgulanır (satır 589–595). Yani biçimsel çerçevede dizge alfabesi Σ'nın dışındaki semboller stimulus'un parçası değildir; ama yöntem bölümü destek farklarını ya da çıktı boyutu doldurmalarını ele almaz. Satır 508: softmax-normalize LM'lerde olasılık hep >0'dır. [KAYNAK] |
| Kiegeland vd., arXiv 2410.13086, "Reverse-Engineering the Reader" | `special token`, `normaliz*`, `softmax` taramasında ilgili ifade yok. (Bu preprint'in ACL 2026 sürümünü ayrıca görmedim; projedeki "noktalama kelime surprisal'ına katılmaz" kuralının kaynağı bu metinde taramayla bulunamadı, repo `CLAUDE.md`'sine dayanıyor.) [KAYNAK; negatif bulgu] |
| Kuribayashi vd., arXiv 2311.07484 "Psychometric Predictive Power of Large Language Models" | Yalnızca başlığı arXiv API'sinden doğruladım; metni okumadım. |
| Talimat-ayarlı/hizalanmış model + okuma süresi makalesi | arXiv arama sorguları (instruction-tuned / RLHF × reading times) ilgili bir kayıt döndürmedi. Bu alt soru **yanıtsız**; "literatürde ele alınmıyor" iddiası kanıtlanmış değil, yalnızca "bulunamadı". |

[ÇIKARIM] Sonuç: bakılan kaynaklar özel token kütlesini ya yok sayıyor ya da hiç konu etmiyor; fiili uygulama "tam softmax, ek id'ler dahil". Bir norm olarak "ihmal edilir" demek mümkün, ama bunu açıkça yazan bir kaynak bulunamadı.

### 4.2 Tülu 3 ek id'leri gerçekte nedir

- `allenai/Llama-3.1-Tulu-3-8B-SFT`, `…-DPO` ve `allenai/Llama-3.1-Tulu-3-8B` (final/RLVR) `tokenizer_config.json` dosyalarında `added_tokens_decoder` yalnızca **tek** kayıt içerir: `128256 → "<pad>"` (`special: true`). Üç depoda aynı. (huggingface.co/allenai/…/raw/main/tokenizer_config.json) [KAYNAK]
- Aynı depolarda `config.json`: `vocab_size = 128264`; Base Llama-3.1-8B: `128256` (yerel önbellekteki config). [KAYNAK]
- Yani 128257–128263 (7 id) tokenizer'da karşılığı olmayan **dolgu satırlarıdır**; hiçbir metin bu id'lere tokenize edilemez. [ÇIKARIM: tokenizer yalnız 1 ek kayıt verdiği ve 128264−128257 = 7 olduğundan]
- Neden 128264: Tülu 3'ün eğitim kodunda (`allenai/open-instruct`, `open_instruct/finetune.py` satır 635 ve `dpo_tune_cache.py` satır 358) `model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)` var; 128257 → 8'in katı olan 128264. [KAYNAK: kodun main dalı, bugünkü sürüm; checkpoint'in üretildiği commit'i doğrulamadım]
- Chat işaretçileri (`<|user|>`, `<|assistant|>`, `<|system|>`) **özel token değil**, düz metindir: chat template'te `'<|user|>\n' + …` şeklinde dize olarak geçer; bitiş için Base'in zaten sahip olduğu `eos_token` (`<|end_of_text|>`, 128001) kullanılır (tokenizer_config chat_template; ayrıca Tülu 3 makalesi Ek B.3, Figure 27, arXiv 2411.15124 metin satır 2970–3032). [KAYNAK] Dolayısıyla "8 eklenmiş sohbet/özel token" tanımı düzeltilmeli: 1 `<pad>` + 7 dolgu satırı.
- Tülu 3 makalesinde (metin taraması: `vocab`, `embedding`, `resiz`, `pad token`) ek embedding satırlarının nasıl ilklendirildiğine dair bir ifade **bulunamadı**. [KAYNAK; negatif]
- `resize_token_embeddings` varsayılanı, kurulu `transformers` 5.10.2 kaynağında `mean_resizing=True` (modeling_utils.py:2744; yeni satırlar eski satırların ortalama/kovaryansından örneklenir). Config'te `transformers_version` 4.43.4 yazıyor; o sürümün varsayılanını doğrulamadım. Hangi ilklendirmenin kullanıldığı bu yüzden **belirsiz**. [KAYNAK: kısmi]
- Dolgu satırları ve `<pad>` eğitimde hedef olmaz: pad hiçbir yerde gerçek hedef olarak görünmez, yani bu satırlara yönelik doğrudan gradyan beklenmez; ama softmax paydasında yer aldıkları için dolaylı baskı olabilir (çıktı kütlesini aşağı iter). Ölçülen ~10⁻⁶ ortalama kütle bununla uyumludur. [ÇIKARIM]
- Ham metinde (`--prompt-mode raw`, BOS 128000) bu id'ler hiç girdi olarak görünmez. [ÇIKARIM: tokenizer onları üretemez]

### 4.3 Kuramsal argüman: doğru estimand hangisi

- **Tam softmax**: $p(w_t \mid \text{bağlam}) = \exp z_w / \sum_{v \in V_{\text{tam}}} \exp z_v$. Özel id'lere verilen kütle "kayıp" olasılıktır; gözlenen metinde asla gerçekleşemeyecek olaylara harcanmıştır.
- **Maskele + yeniden normalize**: $p'(w) = p(w)/(1-m)$, $m$ = özel id kütlesi; yani "sonraki token özel değildir" koşullu dağılımı. Surprisal $-\log(1-m)$ kadar düşer; $m\ge0$ olduğundan değişim her zaman aynı işaretlidir (azalma).
- Giulianelli vd.'nin biçimsel çerçevesi dizeleri Σ üzerinde tanımlar, EOS'u ayrı bir kontrol sembolü sayar (§4.1). [ÇIKARIM] Bu çerçevede Σ dışı sembollerin kütlesini koşullamak (maskelemek) daha "saf" bir estimanddır: insan okuyucunun karşılaşabileceği olaylar üzerinde tanımlı bir dağılım. Ama Base'in kendisi de 256 ayrılmış (reserved) id + BOS/EOS gibi hiçbir zaman gözlenmeyen id'lere kütle verir ve bunlar da maskelenmemiştir; tam bir "yalnız Σ" yaklaşımı için bunları da maskelemek gerekirdi. Mevcut Base de "tam softmax"tır, bu yüzden tam softmax, Base ile aynı protokolü sürdürür.
- **Aşama karşılaştırılabilirliği**: Fark yalnızca post-trained aşamalarda eklenen 8 satırdan gelir; Base'e kıyasla sistematik, tek yönlü (post-trained surprisal'ı hafifçe yüksek) bir sapma yaratır: $\approx m$. Maskeleme bu asimetriyi (8 satırlık) ortadan kaldırır; ama aşamalar arası asıl fark (PPL 7.5→15.6, [PROJE]) $m$'nin birkaç büyüklük mertebe üstündedir. SFT↔DPO↔RLVR kıyasında üç aşama da aynı 128264 desteği kullandığı için karşılaştırma zaten tutarlıdır; yalnız Base↔post-trained kıyasında (H-R3 eş koşulu, SFT − Base nötr) destek farkı sapması söz konusudur. [ÇIKARIM]
- Pimentel & Meister ve Oh & Schuler'in düzeltmeleri (kelime olasılığı, boşluk) bu sorunun ayrı eksenidir; özel token kütlesi Oh & Schuler'in $P(\Omega)\le1$ sorununun yanında ihmal edilebilir mertebededir. [ÇIKARIM]

## 5. Nicel sınır hesabı

Girdiler [PROJE]: özel token kütlesi $m$ ortalama 4.1/4.5/4.4×10⁻⁶ (SFT/DPO/RLVR), maksimum 2.9–3.6×10⁻⁴; LME'de analiz edilen konumlarda ortalama 1.6–2.1×10⁻⁶, maksimum 1.3–3.6×10⁻⁴.

1. **Token başına tam sınır** [ÇIKARIM, kesin]: yeniden normalizasyon surprisal'ı $-\ln(1-m)$ kadar azaltır. $m=3.6\times10^{-4}$ için $3.6006\times10^{-4}$ nat = $5.19\times10^{-4}$ bit; $m=4.5\times10^{-6}$ için $4.5\times10^{-6}$ nat = $6.5\times10^{-6}$ bit (kodda surprisal bit cinsinden, §3). Kelime surprisal'ı alt-token toplamı olduğundan sapma, kelimenin alt-token sayısı $k$ ile en çok $k$ katına çıkar (OLMo/Llama kelimelerinin çoğu 1–3 alt-token).
2. **ΔLogLik'e yansıma** [ÇIKARIM, buluşsal; kesin bir sınır değil]: yordayıcı $x$ (surprisal), $x+\delta$ olur; $|\delta|\le \varepsilon$. LME log-olabilirliği yordayıcı ölçeğine göre düzgündür; PPP'nin yordayıcı bozulmasına birinci derece duyarlılığı kabaca $\Delta\text{PPP}\lesssim 2\cdot\text{PPP}\cdot(\|\delta\|/\|x_{\text{etkin}}\|)$ ile ölçeklenir (yordayıcının etkin sinyal normuna göre göreli bozulma). Kelime surprisal'ının standart sapmasını ~3 bit alıp (Base PPP'si GECO'da ≈ 3×10⁻³ nats/gözlem, `wave2-findings.md` satır 30) en kötü durumda **her** konumda tam maksimum sapmayı ($5.2\times10^{-4}$ bit, k=1) varsayarsam göreli bozulma ≈ $1.7\times10^{-4}$ ve $\Delta\text{PPP}\lesssim 2\times3\times10^{-3}\times1.7\times10^{-4}\approx1.0\times10^{-6}$ nats/gözlem $=0.001\times10^{-3}$.
   - Bu, TOST sınırının ($0.13\times10^{-3}$) **%0.8'i**, keşifteki aşama kaybının ($0.45$–$0.55\times10^{-3}$) **%0.2'si**.
   - Gerçekçi durum: etkin sapma ~ rms. Ortalama ≈2×10⁻⁶, maksimum ≈3.6×10⁻⁴ ise rms ≤ $\sqrt{\text{ort}\cdot\text{maks}}\approx2.7\times10^{-5}$ nat ($3.9\times10^{-5}$ bit; Cauchy–Schwarz, çünkü $\mathbb{E}[m^2]\le \max\cdot\mathbb{E}[m]$). Göreli bozulma ≈ $1.3\times10^{-5}$, $\Delta\text{PPP}\lesssim 8\times10^{-8}$ = $8\times10^{-5}\times10^{-3}$; TOST sınırının **~%0.06'sı**.
   - Aşamalar *arasındaki* fark daha da küçüktür: SFT/DPO/RLVR ortalama kütle farkı ≤ $0.4\times10^{-6}$ ve ortak bileşen aşamalar arası çıkarmada iptal olur.
3. Uyarı [ÇIKARIM]: 2. adımın "2·PPP·göreli bozulma" kuralı bir büyüklük mertebesi tahminidir; kesin bir sınır istenirse bunu doğrudan maskeli yeniden koşuyla (§6, B) ölçmek gerekir. Mertebe, TOST sınırından iki–üç büyüklük altında kaldığı için sonuç bu yaklaşıklığa duyarlı değil.

## 6. Alternatifler ve trade-off'lar

| Seçenek | Artı | Eksi |
|---|---|---|
| **A. Tam softmax (mevcut)** | Base ile aynı protokol; ek iş yok; Kilit 1 sonrası değişiklik yok (replikasyon PPP'si hesaplanmadan kilitlenen protokol sapmaz). | "Destek farkı" itirazı; yanıt ölçülmüş $m$ ve §5 sınırı. |
| **B. Mask + yeniden normalize, yeniden koşu (~1 GPU-saat, Modal)** | Destek farkı sorusunu ampirik kapatır; makalede tek satır "etkisiz" demek yerine sayı verir. | Kilit 1 sonrası protokol değişikliği izlenimi; "ne zaman kararlaştırıldı" kaydı gerekir (çözüm: duyarlılık analizi olarak, birincil olarak değil). |
| **C. Hem Base hem post-trained için tam "yalnız Σ" maskesi (özel + rezerve + BOS/EOS)** | Kuramsal olarak en saf estimand. | Kapsam genişler; literatürde örneği bulunamadı; kazanç ihmal edilebilir. |
| **D. Yalnız 128256–128263'ü maskele, Base'e dokunma** | Destek farkını tam kapatır (Base'in satırları zaten bu satırlara sahip değil). | = B; yalnız post-trained'te işlem. |

## 7. Makalede raporlama önerisi (tek cümle)

"Tülu 3 SFT/DPO/RLVR checkpoint'leri çıktı katmanında Base'e göre sekiz ek id taşır (biri `<pad>`, yedisi 8'in katına dolgu); bu id'lerin softmax kütlesi token başına ortalama ≈4×10⁻⁶ (en fazla 3.6×10⁻⁴) olduğundan, yeniden normalizasyonun surprisal'ı en çok 3.6×10⁻⁴ nat değiştireceği ve bunun TOST sınırının ≈%1'inden az olduğu hesaplanmış, bu nedenle tam softmax kullanılmıştır." (İsteğe bağlı eşlik: "maskeli yeniden hesaplama sonuçları nitel olarak değişmedi" — yalnız B koşulursa yazılır.)

## 8. Açık sorular

1. 128256–128263 satırlarının ilklendirmesi (ortalama-örnekleme mi, N(0, 0.02²) mi) ve `lm_head` satırlarının eğitimdeki davranışı birincil kaynaklarda doğrulanamadı; ölçülen kütle bu yüzden yalnız ampirik olarak savunuluyor.
2. Tülu 3 eğitim koşusunda kullanılan `open-instruct` commit'inde `resize_token_embeddings` çağrısı aynı mıydı? (Yalnız main dalı okundu.)
3. Pimentel & Meister ve Giulianelli vd. metinleri yalnız anahtar sözcük taramasıyla incelendi; tam okuma yapılsa ihmal edilmiş bir not çıkabilir. Kiegeland vd.'nin ACL 2026 sürümü bu notta okunmadı.
4. Talimat-ayarlı / hizalı LM'lerle okuma süresi tahmini yapan çalışmaların özel token ele alışı: arama sonuç vermedi; ayrıca (Kuribayashi vd. dahil) doğrudan okuma yapılmadı.
5. Maskeli yeniden koşu (B) bir duyarlılık analizi olarak çalıştırılacaksa, yalnız `word_id >= 2` konumları ve aynı doğrulama logitleri üzerinde ölçmek yeterli olabilir; Modal'a gitmeden mevcut doğrulama logitleri tüm konumlar için bu farkı doğrudan hesaplatabilir (bu notta yeniden ölçüm yapılmadı).
