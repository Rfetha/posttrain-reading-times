# F1 — İçerik, İş Paketli Takvim ve Uygulama Planı (Birleştirilmiş Nihai Sürüm)

> Bağlı doküman: `f1-arastirma-gundemi.md` (son güncelleme 9 Aralık 2026)  
> Birincil Hat: **CogSci 2027** (1 Şubat 2027, 6 sayfa, arşivsel değil) $\rightarrow$ **TACL** (7–10 sayfa, aylık, ücretsiz açık erişim)  
> İkincil / Alternatif Sıra: **TACL** $\rightarrow$ **ARR / EMNLP 2027** veya **CoNLL 2027** $\rightarrow$ **Cognitive Science** / **JML**  
> Paralel Geri Bildirim (Arşivsel Değil): **AMLaP 2027**

## 1. İçerik ve Yöntem Kalkanı (Hakem İtirazlarını Kapatma)

### A. Konumlandırma ve Nedensel Çerçeve
- **Binz vd. (2026) ayrımı:** Giriş ve Tartışma'da [Binz vd. (2026)](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2605.07632) çalışmasının yalnızca uç noktaları (*Base* vs. *Instruct/Thinking*) ve davranışsal görevleri (PSYCH-201) kıyasladığını; F1'in ise **aynı eğitim zinciri içinde ara aşamaları (SFT → DPO → RLVR)** ayırıp **insan okuma süreleri ($\Delta\text{LogLik}$ / PPP)** üzerinde mekanistik test yaptığını netleştir.
- **CogSci triage kalkanı:** [CogSci 2027](https://cognitivesciencesociety.org/submissions/) insan bilişi/mekanizma bağı zayıf görülen yapay zekâ bildirilerini hakeme göndermeden *desk-reject* (triage) edebiliyor. Bu yüzden makaleyi *"model performansı"* değil, **"her post-training aşamasının insan benzeri öngörü üzerindeki yönü ve bilişsel mekanizması"** ekseninde kur; karma veya negatif sonuçlar da bu çerçevede güçlü yayın üretir.

### B. Model, Tokenizer ve Girdi Disiplini
- **Doğrulanmış tek-zincir checkpoint'ler:**
  - **OLMo 2 7B ([HuggingFace Koleksiyonu](https://huggingface.co/collections/allenai/olmo-2)):** `allenai/OLMo-2-1124-7B` (Base) $\rightarrow$ `OLMo-2-1124-7B-SFT` $\rightarrow$ `OLMo-2-1124-7B-DPO` $\rightarrow$ `OLMo-2-1124-7B-Instruct` (RLVR).
  - **Olmo 3 7B ([Model Kartı](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct-DPO)):** `allenai/Olmo-3-7B` (Base) $\rightarrow$ `Olmo-3-7B-Instruct-SFT` $\rightarrow$ `Olmo-3-7B-Instruct-DPO` $\rightarrow$ `Olmo-3-7B-Instruct` (RLVR); aynı base üzerinden `Think` zinciri de açık.
- **Chat template ve kayan pencere (sliding window):** Okuma süresi derlemleri düz metin olduğu için *raw continuation* ile minimal sohbet şablonu arasındaki surprisal farkını pilotla test et. Uzun pasajlarda yapay surprisal sıçramasını önlemek için sabit kayan pencere (`max_len=2048, stride=512`) kullanıp yalnız örtüşmeyen token'ların olasılıklarını al; sayısal kararlılık için `log_softmax` işlemini `float32` hesapla.
- **Alt-kelime → kelime birleştirme ve entropi:** Kiegeland vd. (ACL 2026) uyarıları doğrultusunda boşluk ön eklerini tüm modellerde aynı kuralla topla; noktalama işaretlerini kelime surprisal'ına dahil etme. Sonraki-token entropisi $H(P)$ için kelimenin **ilk alt-token'ındaki** entropiyi ana ölçüt, alt-token ortalamasını duyarlılık kontrolü olarak sabitle.

### C. İstatistik, Göz Takibi Ölçümleri ve PPP ($\Delta\text{LogLik}$) Protokolü
- **Okuma süresi ölçümleri:** Derlemler arası uyumu sağlamak için ana ölçütü (*first-pass* / *go-past* / *total reading time*) baştan sabitle; 0 ms (atlanan) kelimeleri dışlama veya ayrı analiz etme kararını tüm modellerde sabit tut. Dundee/GECO erişimi gecikirse **Natural Stories**'i hazır yedek olarak devreye al.
- **Tam baseline:** Kelime uzunluğu, log-frekans, metin/satır içi konum ve **spillover** ($w_{i-1}$, $w_{i-2}$ uzunluk, frekans ve surprisal).
- **Out-of-sample $\Delta\text{LogLik}$ ve LME:** Katılımcı veya metin bazlı $K$-katlı çapraz doğrulama üzerinden *out-of-sample* log-olabilirlik farkı hesapla. Ana karşılaştırmayı kararlı olan *random intercepts* modeliyle kilitle; *random slopes*'u yakınsayan alt modellerde (`bobyqa` / `MixedModels.jl`) sağlamlık kontrolü olarak raporla. 4 aşama × 4 derlem karşılaştırmalarında FDR veya Holm-Bonferroni düzeltmesi uygula.

### D. Mekanizma Testleri (H3 ve Yapı Bazlı Ayrıştırma)
- **Temperature Scaling ($T$) ve PPL eşitleme:** Hafta 2'de validasyon alt kümesi logit özetlerini saklayarak Hafta 4'te yeniden inference koşmadan $P_T(w) \propto P(w)^{1/T}$ için $T \in [0.5, 2.5]$ optimizasyonu yap (Liu vd., ACL 2024):
  - $T$ ölçeklemesi PPP kaybını geri alıyorsa $\rightarrow$ bozulma **kalibrasyon / entropi daralması** kaynaklıdır (Chai, Zhang & Warstadt, CoNLL 2026 ile uyumlu).
  - $T$ ölçeklemesine rağmen aşama farkı sürüyorsa $\rightarrow$ post-training **kelimelerin göreceli dilsel olasılık sıralamasını** gerçekten değiştirmiştir.
  - **Eşit perplexity kontrolü:** Her aşama için $T$'yi validasyon PPL'si Base modele eşitlenecek şekilde seçerek ikinci bir kontrol koş; ek olarak pasaj ortalama surprisal'ını kovaryat ekle.
- **Yapı bazlı ayrıştırma (E):** Genel PPP eğrisinin yanına şu üç kesiti ekle:
  1. Kelime sıklığı çeyrekleri (düşük sıklıklı kelimelerdeki kopuş)
  2. Bağlam entropisi dilimleri (yüksek belirsizlik vs. yüksek öngörülebilirlik)
  3. Sözdizimsel zorluk / *garden-path* ve bağımlılık mesafesi (*dependency length*) bölgeleri
- **TACL uzatması için rezerv:** 13B/32B ölçek kontrolü, MECO-TR ve katman-bazlı içsel sinyaller (Tsipidi vd., ACL 2026) CogSci sonrasındaki 7–10 sayfalık TACL sürümüne ayrılır.

### E. CogSci 2027 (6 Sayfa) İskeleti
- **Sayfa 1:** Motivasyon, Kuribayashi / Aoyama / Binz boşluğu ve H1–H3 hipotezleri.
- **Sayfa 2:** OLMo 2/3 aşamaları, okuma derlemleri (Dundee, Provo, GECO, MECO-EN), LME baseline + $\Delta\text{LogLik}$ protokolü.
- **Sayfa 3–4:** Aşama başına PPP eğrileri + entropi daralması, PPL-eşitlemeli *temperature scaling* sonuçları.
- **Sayfa 5:** Yapı bazlı hata analizi (frekans, entropi, sözdizimsel zorluk).
- **Sayfa 6:** Bilişsel çıkarım ("insan dil işlemlemesi modeli olarak LLM'lere post-training'in bedeli") ve sınırlılıklar.

## 2. Takvim Planı ve İş Paketleri (8 Ara 2026 – 1 Şub 2027)

### A. Özet 8 Haftalık Çizelge

| Hafta | Tarih | Odak İşler ve Sorumluluk | Kontrol Noktası / Karar Kapısı |
|---|---|---|---|
| **1** | 8–15 Ara | **[F]** OLMo 2/3 7B checkpoint'leri + derlemler (Dundee, Provo, GECO, MECO-EN); chat template & kayan pencere pilotu **[E]** Derlem okuma ölçütü standardizasyonu | Tokenizer, şablon ve ölçüt kuralı dondu |
| **2** | 16–22 Ara | **[F]** Tüm aşamalardan kelime surprisal + sonraki-token entropisi çıkarımı + validasyon logit özetleri **[E]** Veri temizlik kontrolü | PPL ve entropi ilk grafikleri |
| **3** | 23–29 Ara | **[F]** LME baseline + *out-of-sample* $\Delta\text{LogLik}$ (PPP) boru hattı **[E]** İlk aşama eğrileri okuması + bağımlılık mesafesi ön etiketlemesi | **Kapı 1:** Eğriler gürültülüyse yeni analize geçmeden birim/baseline düzelt |
| **4** | 30 Ara – 5 Oca | **[F]** H3: *Temperature scaling* ($T$) + PPL-eşitlemeli kontrol **[E]** Sözdizimsel zorluk alt kümeleri **[F+E]** CMCL 2027 OpenReview kontrolü | Mekanizma sonuçları netleşti |
| **5** | 6–12 Oca | **[E]** Yapı bazlı analiz (frekans, entropi, sözdizimsel zorluk dilimleri) **[F]** FDR düzeltmeleri ve nihai grafikler | **Kapı 2:** Tüm ana figür ve tablolar dondu |
| **6** | 13–19 Oca | **[F]** Yöntem + Sonuçlar taslağı **[E]** Giriş + Yapı Analizi + Tartışma taslağı | Tam 6 sayfa ilk taslak |
| **7** | 20–26 Oca | **[F+E]** İç hakemlik turu, çift kör temizlik, figür/tablo sadeleştirme, 6 sayfa sınırı kontrolü | **Kapı 3 (25 Oca):** Temel analizler oturmadıysa TACL moduna geç |
| **8** | 27 Oca – 1 Şub | **[F+E]** Son literatür kontrolü (`arXiv 2605+`), PDF derleme, **30–31 Ocak'ta erken yükleme** | **CogSci 2027 teslimi** (1 Şub kapanış; karar Nisan başı) |

### B. Haftalık Detaylı İş Paketleri (WP1.1–WP8.3)

#### Hafta 1 (8–15 Aralık) — Kurulum, Veri ve Girdi Kilidi
- **WP1.1 [F]:** `OLMo-2-1124-7B` ve `Olmo-3-7B` zincirlerinin (Base, SFT, DPO, RLVR/Instruct) HuggingFace indirme + `transformers` yükleme testini yap.
- **WP1.2 [F+E]:** Dundee, Provo, GECO ve MECO-EN verilerinin fiziksel erişimini 1. gün doğrula (geciken olursa Natural Stories'i ekle); tüm derlemleri tek şemada (`subject_id`, `text_id`, `word_id`, `word`, `RT`, `word_len`, `log_freq`) birleştir.
- **WP1.3 [E]:** Her derlem için ana okuma ölçütünü (*first-pass* / *go-past* / *total*) ve 0 ms dışlama kuralını sabitle.
- **WP1.4 [F]:** Provo üzerinde chat template vs. ham metin + kayan pencere (`max_len=2048, stride=512`, `float32 log_softmax`) pilotunu koş; Kiegeland vd. (ACL 2026) alt-kelime → kelime birleştirme kuralını kilitle.
- **Çıktı:** Donmuş veri şeması, tokenizer birleştirme fonksiyonu ve girdi kuralı.

#### Hafta 2 (16–22 Aralık) — Surprisal ve Entropi Çıkarımı
- **WP2.1 [F]:** 4 checkpoint'ten 4 derlemdeki tüm kelimeler için kelime düzeyinde surprisal ve sonraki-token entropisi $H(P)$ (ana: ilk alt-token; kontrol: ortalama) çıkar; validasyon alt kümesinin $T$-scaling için gereken logit özetlerini diske kaydet.
- **WP2.2 [F]:** Aşama başına ortalama korpus perplexity (PPL) ve entropi dağılımı grafiklerini çiz; olağandışı token/uzunluk sıçraması kontrolü yap.
- **WP2.3 [E]:** Derlemlerdeki sorunlu satırları (noktalama yapışması, sayı/özel karakter) gözden geçirip temizlik listesini onayla.
- **Çıktı:** 4 aşama × 4 derlem surprisal + entropi tablosu ve ilk PPL/entropi grafikleri.

#### Hafta 3 (23–29 Aralık) — Baseline, LME ve PPP ($\Delta\text{LogLik}$)
- **WP3.1 [F]:** Spillover değişkenlerini ($w_{i-1}$, $w_{i-2}$ uzunluk, frekans, surprisal) tabloya ekle; katılımcı/metin bazlı $K$-katlı çapraz doğrulama bölmelerini oluştur.
- **WP3.2 [F]:** Baseline LME ve `+surprisal` modellerini (*random intercepts* ana model + yakınsayan alt modellerde *random slopes* kontrolü) koşup *out-of-sample* $\Delta\text{LogLik}$ skorlarını hesapla.
- **WP3.3 [E]:** İlk aşama-bazlı PPP eğrilerini yorumla; Hafta 5'e hazırlık için `spaCy` / bağımlılık ayrıştırıcısı ile *dependency length* ön etiketlemesini başlat.
- **Kapı 1 (29 Aralık):** Eğriler gürültülüyse yeni analize geçmeden birim/spillover kuralını düzelt.

#### Hafta 4 (30 Aralık – 5 Ocak) — Mekanizma Testleri (H3)
- **WP4.1 [F]:** Kaydedilmiş validasyon logit özetleri üzerinden **temperature scaling** ($T \in [0.5, 2.5]$) optimizasyonunu yap; optimal $T^*$ ile 1 final geçiş koşup PPP geri kazanımını ölç.
- **WP4.2 [F]:** **Eşit perplexity kontrolü** (PPL'si Base modele eşitlenmiş $T$ + pasaj ortalama surprisal kovaryatı) sonuçlarını üret.
- **WP4.3 [E]:** Bağımlılık mesafesi ve *garden-path* / sözdizimsel zorluk alt kümelerini son hâline getir.
- **WP4.4 [F+E]:** CMCL 2027 OpenReview sayfasını kontrol et.
- **Çıktı:** Entropi daralması vs. yapısal olasılık değişimi ayrımını gösteren kesin mekanizma grafikleri.

#### Hafta 5 (6–12 Ocak) — Yapı Bazlı Psikodilbilimsel Analiz
- **WP5.1 [E]:** Kelime sıklığı çeyrekleri, bağlam entropisi dilimleri ve sözdizimsel zorluk (*garden-path* / uzun mesafe) alt kümelerinde aşamalar arası bozulma örüntülerini analiz et.
- **WP5.2 [F]:** Alt grup testleri için FDR / Holm-Bonferroni düzeltmelerini uygula.
- **WP5.3 [F+E]:** Makalede yer alacak 3–4 ana figürü ve 1–2 özet tabloyu yüksek çözünürlükte kilitle.
- **Kapı 2 (12 Ocak):** Tüm deneyler, istatistikler, figürler ve tablolar dondu.

#### Hafta 6 (13–19 Ocak) — 6 Sayfalık CogSci Taslağının Yazımı
- **WP6.1 [E]:** Giriş (Kuribayashi / Aoyama / Binz ayrımı + bilişsel mekanizma vurgusu), Yapı Bazlı Analiz ve Tartışma bölümlerini yaz.
- **WP6.2 [F]:** Yöntem (checkpoint'ler, tokenizasyon, LME/CV, $T$-scaling) ve Ana Sonuçlar (PPP eğrileri + H3 mekanizması) bölümlerini yaz.
- **WP6.3 [F+E]:** CogSci 6 sayfa şablonunda birleştirip ilk tam taslağı çıkar.
- **Çıktı:** Tam 6 sayfalık birinci taslak.

#### Hafta 7 (20–26 Ocak) — İç Hakemlik, Kısaltma ve Çift Kör Temizlik
- **WP7.1 [F+E]:** CogSci triage riskine karşı "insan dil işlemlemesi iddiası" açısından metni eleştirel oku; fazla teknik ayrıntıyı sadeleştirip bilişsel yorumu öne çıkar.
- **WP7.2 [F]:** Çift kör temizlik yap (yazar adları, kurum, HuggingFace/GitHub kullanıcı adları, teşekkür notu gizli).
- **Kapı 3 (25 Ocak):** Temel analizler ve 6 sayfa metin oturmadıysa acele teslim yerine otomatik olarak **1 Mart 2027 TACL** moduna geç.

#### Hafta 8 (27 Ocak – 1 Şubat) — Son Tarama ve Teslim
- **WP8.1 [E]:** `arXiv 2605+` + `"reading time"` + `"post-training"` son literatür taramasını tekrarla; ilgili yeni ön baskı varsa Giriş/Tartışma'ya ekle.
- **WP8.2 [F]:** Kaynakça tutarlılığını, figür okunabilirliğini ve PDF sayfa sınırını (6 sayfa + sınırsız kaynakça) son kez doğrula.
- **WP8.3 [F+E]:** **30–31 Ocak** içinde gönderim portalına yüklemeyi tamamla; 1 Şubat'ı bekleme.
- **Çıktı:** CogSci 2027 resmî gönderimi tamamlandı (hakem raporları 5 Mart, karar Nisan başı, final 7 Mayıs 2027).

## 3. Dergi ve Mekan Gönderim Sırası (9 Ay Kilidine Dikkat)

1. **CogSci 2027** (1 Şubat 2027, 6 sayfa): Bildiri kitabı arşivsel sayılmadığı için ilk vitrin.
2. **TACL** (her ayın 1'i; ilk gönderim 7–10 sayfa, final maks. 12 sayfa): Ücretsiz açık erişim; CogSci'nin genişletilmiş (13B/32B + MECO-TR) versiyonu için ana dergi hedefi. Kabulde **ACL/EMNLP/EACL/NAACL** sunum hakkı açılır; ret durumunda konferans yolu hemen açıktır.
3. **ARR / EMNLP 2027 veya CoNLL 2027:** Yalnızca **TACL'den sonra** tercih edilmeli; [4 Kasım 2026 TACL kuralı](https://transacl.org/index.php/tacl/announcement) gereği son 9 ay içinde ARR/ACL/EMNLP'ye giren makale (desk-reject/kura dışı dahil) TACL'e gönderilemez.
4. **Cognitive Science** (Wiley — ULAKBİM/DEÜ anlaşmasıyla) veya **Journal of Memory and Language (JML)** (Elsevier — abonelik yolu ücretsiz): TACL hattı dışında kalan ikincil dergi seçenekleri.

| Mekan | Son Tarih / Pencere | Etkinlik / Karar | Stratejik Not |
|---|---|---|---|
| **CogSci 2027** | **1 Şubat 2027** | 28–31 Temmuz 2027, Bilbao | Hakem raporları 5 Mart, karar Nisan başı, final 7 Mayıs 2027 ([CogSci Submissions](https://cognitivesciencesociety.org/submissions/)). |
| **TACL** *(Dergi)* | **Her ayın 1'i** (1 Mart, 1 Nisan, 1 Mayıs...) | ~1 ay karar süresi | İlk gönderim 7–10 sayfa (ekler hariç), final maks. 12 sayfa ([TACL](https://transacl.org/)). |
| **CMCL 2027** *(COLING atölyesi)* | Muhtemelen **Ocak 2027** *(OpenReview'dan teyit et)* | 12 Mayıs 2027, Makao | [ACL Workshop Portalı](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027)'nda COLING 2027 çalıştay kabul bildirimi 6 Şubat 2027 görünüyor. |
| **ARR Mart/Nisan Döngüsü** | **Mart 2027 sonu** *(tahmini)* | **EMNLP 2027** (Kasım 2027) | [ARR takvimi](https://aclrollingreview.org/dates) 10 haftalık döngülerle ilerliyor (9 ay TACL kilidine dikkat). |
| **CoNLL 2027** *(ACL ile)* | **Şubat sonu – 25 Nisan 2027** arası | 18–19 Ağustos 2027, Kyoto | [ACL 2027 çalıştayları](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027) doğrudan gönderim son tarihi 25 Nisan 2027 (ARR şartı yok). |
| **AMLaP 2027** *(Özet)* | **Mayıs 2027** *(geleneksel aralık)* | Eylül 2027 (Avrupa) | [AMLaP](https://www.amlap.org/) arşivsel değildir; paralel geri bildirim için uygundur. |

## 4. Gönderim Öncesi Kontrol Listesi

- [ ] Doğrulanmış OLMo 2 / Olmo 3 checkpoint zincirleri, sabit *chat template* ve kayan pencere (`max_len=2048, stride=512`, `float32`) kuralı doğrulandı
- [ ] Kiegeland vd. (ACL 2026) alt-kelime → kelime birleştirme ve ilk alt-token entropi kuralı uygulandı
- [ ] Okuma süresi ölçütü, 0 ms dışlama kuralı, *out-of-sample* $\Delta\text{LogLik}$, spillover ($w_{i-1}, w_{i-2}$) ve FDR düzeltmesi tamamlandı
- [ ] *Temperature scaling* ($T$) ve PPL-eşitlemeli kontroller eklendi
- [ ] Yapı bazlı analiz (sıklık, entropi, bağımlılık mesafesi / *garden-path*) tamamlandı
- [ ] Çift kör temizlik (yazar adı, kurum, GitHub/HuggingFace kullanıcı adı yok) yapıldı
- [ ] `arXiv 2605+` + `reading time` + `post-training` son literatür taraması tekrarlandı