# Etki Büyüklüğü Literatürü — Surprisal PPP, Model Farkları ve Post-Training

> **Bu doküman nedir?** "Etki çok küçük" hakem itirazına hazırlık için birincil kaynaklardan (arXiv, ACL Anthology, dergi/yayıncı özetleri) derlenmiş literatür notudur. Sorular: (1) surprisal'ın okuma süresine katkısı tipik olarak ne büyüklükte, (2) LM'ler arası PPP farkları ne büyüklükte ve nasıl raporlanıyor, (3) talimat ayarı/RLHF/DPO'nun PPP'ye etkisini doğrudan ölçen çalışmalar, (4) küçük ama güvenilir etki nasıl savunulur, (5) bizim etkimiz bu tabloda nerede. Sayılar kaynaktan alınmıştır; "figürden okundu" yazanlar grafik ekseninden kaba okumadır (±%5–10). Bizim birimimiz: **×10⁻³ nat/gözlem**, okur düzeyinde gözlem, metin-gruplu K-katlı CV, test log-olabilirlik farkı (bkz. [project-status.md](project-status.md) §PPP).

---

## 0. Bizim Etkimiz (karşılaştırma için sabit referans)

| Kıyas | Mutlak kayıp (×10⁻³ nat/gözlem) | Base PPP | Göreli kayıp |
|---|---:|---:|---:|
| GECO, OLMo-2, SFT→DPO | −0,228 | ≈2,15 | ≈%10,6 |
| GECO, OLMo-3, SFT→DPO | −0,366 | ≈3,09 | ≈%11,9 |
| Provo, OLMo-2, DPO | — | — | ≈%9 |
| OneStop (önceden kilitli replikasyon), iki aile | −0,228 [−0,331; −0,123] ve −0,137 [−0,199; −0,075] | — | — |
| Natural Stories (SPR) | null | — | — |

**Birim çevirisi hakkında temel not (kaynaksız türetme).** Gauss hatalı iç içe doğrusal modellerde gözlem başına ΔLL ≈ ½·ln(σ²₀/σ²₁) ≈ ½·(kısmi ΔR²) olur (küçük etkilerde). Buna göre bizim Base PPP ≈2–3 ×10⁻³ nat/gözlem, artık varyansın yaklaşık %0,4–0,6'sına; DPO kaybı (0,23–0,37 ×10⁻³) ise artık varyansın yaklaşık 0,05–0,07 yüzde puanına karşılık gelir. LME'de rastgele etkiler nedeniyle bu yalnız yaklaşıktır. Bu türetme, ΔLL'nin RT ölçeğinin doğrusal dönüşümlerine değişmez olduğunu, ama **log-dönüşüm ya da okurlar arası ortalama almaya değişmez olmadığını** gösterir. Bu yüzden aşağıda kaynaklar iki sınıfa ayrıldı: okur düzeyinde gözlem (bizimle **mutlak** olarak kıyaslanabilir, uyarılarla) ve kelime başına ortalama RT (yalnız **göreli** kıyas).

---

## 1. Surprisal'ın Okuma Süresi Tahminine Katkısı: Tipik Büyüklük

### 1a. Okur düzeyinde gözlem — gözlem başına çevrilebilir

| Kaynak | Ölçüt ve veri | Bildirilen sayı | ×10⁻³ nat/gözlem (bizim çeviri) |
|---|---|---|---|
| Goodkind & Bicknell 2018, CMCL ([W18-0102](https://aclanthology.org/W18-0102.pdf)) | Toplam ΔLogLik, GAMM (ML ile), eğitim verisi üzerinde (CV yok); Dundee gaze duration, 289.726 gözlem, 10 okur | 7 LM için ΔLogLik = 151 (2-gram) … 284 (interpolated-optimal) (Tablo 2) | 0,52 … 0,98 |
| Oh & Schuler 2023, TACL ([arXiv 2212.12131](https://arxiv.org/abs/2212.12131)) | Toplam ΔLL, LME (lme4), keşif kümesi, **log-RT**; Natural Stories SPR 384.905 gözlem; Dundee go-past 98.115 gözlem | Figür 1'den okundu: NS ≈380–640; Dundee ≈170–420 | NS ≈0,99–1,66; Dundee ≈1,7–4,3 |
| Kuribayashi vd. 2021, ACL ([2021.acl-long.405](https://aclanthology.org/2021.acl-long.405.pdf)) | Segment başına ortalama ΔLogLik, LME `(1|article)+(1|subj)`; Dundee + BCCWJ-EyeTrack | Değerler yalnız figürlerde | **Çıkarılmadı** (bkz. Doğrulanamayanlar) |

Uyarılar: Goodkind & Bicknell eğitim verisi üzerinde (bizimki held-out), Oh & Schuler log-RT ve keşif kümesi üzerinde (bizim birincil `first_pass` ham ms). Yine de büyüklük mertebesi açık: **okur düzeyinde surprisal katkısı ≈0,5–4 ×10⁻³ nat/gözlem**; bizim Base PPP'miz (≈2,15–3,09) bu aralığın içindedir.

### 1b. Kelime başına okurlar arası ortalama RT — mutlak çeviri yapılamaz

| Kaynak | Ölçüt ve veri | Bildirilen sayı |
|---|---|---|
| Wilcox vd. 2020, CogSci ([arXiv 2006.01912](https://arxiv.org/abs/2006.01912)) | Token başına ortalama held-out ΔLogLik, 10-katlı CV, GAM; okurlar arası ortalama RT | Figür 2'den okundu: Dundee ≈0,003–0,012; NS ≈0–0,011; Brown ≈0,003–0,020 |
| Wilcox vd. 2023, TACL ([arXiv 2307.03667](https://arxiv.org/abs/2307.03667)) | Kelime başına ortalama Δ, 10-katlı CV, ortalama RT; MECO, 11 dil; paired permutation | Figür 1'den okundu: İngilizce gaze duration ≈0,01–0,02; tüm dillerin toplamında gaze duration ≈0,02 |
| Pimentel vd. 2023, TACL ([arXiv 2211.14301](https://arxiv.org/abs/2211.14301)) | Held-out Δllh, **10⁻² nat** biriminde, ortalama RT, GPT-2 small | Mevcut kelime surprisal'ı (Tablo 1): Brown 0,50; NS 1,54; Provo 3,22; Dundee 0,89 (×10⁻²) |
| Kuribayashi vd. 2024, Findings NAACL ([arXiv 2311.07484](https://arxiv.org/abs/2311.07484)) | "Regresyon log-olabilirliğinin token başına ortalamasındaki artış", OLS, ortalama RT; Dundee (first-pass), NS (SPR) | Tablo 1: surprisal PPP ≈4,5–15,7; **birim/ölçek makalede yazmıyor** |

Bu satırlar bizim birimimize çevrilemez. Okurlar arası ortalama almak gürültüyü azaltır, artık varyansı küçültür. Bu da kelime başına ΔLL'yi okur düzeyindeki değerden sistematik olarak büyütür (kaynaksız açıklama, §0'daki türetmeden). Yalnız göreli farklar (yüzde) kıyaslanabilir.

### 1c. Çevrilemeyen diğer ölçütler

- **de Varda & Marelli 2023, ACL ([2023.acl-short.14](https://aclanthology.org/2023.acl-short.14.pdf)):** ΔLogLik dil bazında **standartlaştırılmış** (Figür 1 notu); MECO 10 dil, XGLM 564M–4.5B. Çevrilemez.
- **Shain vd. 2024, PNAS ([doi 10.1073/pnas.2307876121](https://doi.org/10.1073/pnas.2307876121); NSF PAR kopyası okundu):** CDRNN ile test kümesi log-olabilirlik farkının medyanı (10×10 topluluk çiftlerinde), 6 veri kümesi (Brown, Dundee, GECO, NS SPR, NS Maze, Provo), toplam 2,2 milyondan fazla gözlem. Test kümesi başına N çıkarılmadığından gözlem başına çevrilmedi. Nitel bulgu: GPT-2 small, GPT-3'ü anlamlı biçimde geçiyor.
- **Aw vd. 2024, COLM ([arXiv 2312.00575](https://arxiv.org/abs/2312.00575)):** "Davranışsal hizalanma" = kelime başına surprisal ile NS okuma süresi arasındaki Pearson r. ΔLL değil; çevrilemez.

---

## 2. LM'ler Arası PPP Farklarının Büyüklüğü ve Raporlanma Biçimi

| Kaynak | Karşılaştırma | Mutlak fark | Göreli fark (büyük modelin kaybı / küçüğün PPP'si) |
|---|---|---|---|
| Goodkind & Bicknell 2018 | En iyi n-gram (284) vs LSTM (231) | 53 toplam ≈ **0,18 ×10⁻³/gözlem** | ≈%19 |
| | En iyi (284) vs 2-gram (151) | 133 ≈ 0,46 ×10⁻³/gözlem | ≈%47 |
| Oh & Schuler 2023 TACL (figürden) | NS: GPT-2 small (≈615) vs XL (≈500) | ≈115 ≈ **0,30 ×10⁻³/gözlem** | ≈%19 |
| | NS: OPT-125M (≈640) vs GPT-Neo 20B (≈380) | ≈260 ≈ 0,68 ×10⁻³/gözlem | ≈%41 |
| | Dundee: GPT-2 small (≈395) vs XL (≈270) | ≈125 ≈ 1,27 ×10⁻³/gözlem | ≈%32 |
| | Dundee: OPT-125M (≈420) vs OPT-66B (≈180) | ≈2,4 ×10⁻³/gözlem | ≈%57 |
| Kuribayashi vd. 2024 (Tablo 1, ortalama RT) | OPT-125M → OPT-66B | DC 15,65→10,30; NS 15,54→7,78 | DC ≈%34; NS ≈%50 |
| | GPT-2 177M → 1.5B | DC 15,23→10,18; NS 15,61→10,94 | DC ≈%33; NS ≈%30 |
| Liu vd. 2024, ACL ([arXiv 2311.09325](https://arxiv.org/abs/2311.09325)) | Aynı model, yalnız sıcaklık T=1 → T* | Δllh (×1000) | Δllh artışı: Dundee %23–43, NS %60–89, Brown %14–24 |

**Literatür bu farkları nasıl "anlamlı" sayıyor?**

- **Oh & Schuler 2023 (TACL):** Tek tek model farkını test etmiyor. Aile içinde log-PPL ile ΔLL arasındaki eğimi tek yönlü t-testiyle sınıyor (6 testin 5'i p<0,05; GPT-2/NS p=0,07) ve bunu binom testiyle topluyor. Kesin anlamlılık testi ayrı tutulan held-out yarıda yapılıyor ([arXiv 2212.12131](https://arxiv.org/abs/2212.12131), §3.4).
- **Goodkind & Bicknell 2018:** PPL–ΔLogLik doğrusal ilişkisini raporluyor (R² = 0,94, p = 0,0003). Model çiftleri arasında test yok.
- **Wilcox vd. 2020/2023:** Fold'lar üzerinden standart hata ya da %95 GA; Δ'nın sıfırdan farkını paired permutation testiyle sınıyor ([arXiv 2307.03667](https://arxiv.org/abs/2307.03667), §3.3).
- **Shain vd. 2024:** Out-of-sample olabilirlik üzerinde permütasyon testleri ve medyan farkın bootstrap %95 GA'sı (Figür 3 notu).
- **Kuribayashi vd. 2024:** PPP–PPL ilişkisinde Pearson r = 0,55–0,95 (tüm ayarlarda p<0,05).

Ortak örüntü: alan, tek model çiftlerinin farkından çok **sistematik eğilimi** (çok model, çok korpus, binom/eğim testi) yayımlanabilir buluyor. Göreli fark olarak **≈%20–50 aralığındaki ölçek farkları** "ters ölçekleme" bulgusu diye yerleşik kabul görmüş durumda.

---

## 3. Post-Training'in (IT / RLHF / DPO) PPP'ye Etkisini Doğrudan Ölçen Çalışmalar

### 3a. Kuribayashi, Oseki & Baldwin 2024 — Findings of NAACL ([ACL Anthology 2024.findings-naacl.129](https://aclanthology.org/2024.findings-naacl.129); [arXiv 2311.07484](https://arxiv.org/abs/2311.07484); tam metin okundu)

- **Ölçüt:** PPP = surprisal eklenince token başına ortalama log-olabilirlik artışı. OLS (statsmodels), okurlar arası ortalama RT, sıfır ve 3 SD dışı RT'ler ile cümle başı/sonu kelimeler dışlanmış. CV bildirilmemiş; birim bildirilmemiş.
- **Korpus/modeller:** Dundee (first-pass) ve Natural Stories (SPR). 26 LLM. IT modelleri: LLaMA-2 7B/13B/70B chat (RLHF), Falcon 7B/40B instruct (denetimli), GPT-3.5 text-davinci-002 (SFT) ve text-davinci-003 (RLHF).
- **Base → IT ham PPP değişimi (Tablo 1, surprisal; göreli değerler bizim hesabımız):**

| Çift | Dundee | Natural Stories |
|---|---|---|
| LLaMA-2 7B → chat | 10,33→8,97 (**−%13,2**) | 6,41→7,07 (+%10,3) |
| LLaMA-2 13B → chat | 9,44→9,13 (−%3,3) | 5,44→5,93 (+%9,0) |
| LLaMA-2 70B → chat | 8,21→8,67 (+%5,6) | 4,51→5,60 (+%24,2) |
| Falcon 7B → instruct | 9,08→11,18 (+%23,1) | 7,61→8,54 (+%12,2) |
| Falcon 40B → instruct | 8,53→9,06 (+%6,2) | 5,35→5,49 (+%2,6) |
| GPT-3 D2 → GPT-3.5 D2 (SFT) | 9,93→9,35 (−%5,8) | 6,45→5,30 (**−%17,8**) |
| GPT-3 D2 → GPT-3.5 D3 (RLHF) | 9,93→8,91 (**−%10,3**) | 6,45→5,83 (−%9,6) |

- **Ana iddia ve testi:** Ana iddia ham PPP düşüşü değil. IT modelleri, base modellerden kestirilen PPP–PPL regresyon doğrusunun **altında** kalıyor: 34 ayarın 32'sinde, iki yönlü binom testi p<1e-7. Yani IT, PPL'nin öngördüğünden düşük PPP veriyor. **Base–IT çiftleri için doğrudan anlamlılık testi ya da GA yok.** Önceden kayıt yok; replikasyon olarak yalnız farklı istem ("complete the following sentence") ile tutarlılık kontrolü var (Ek B).
- **Bizimle kıyas:** Ham değişimlerin aralığı ≈−%18 ile +%24 arasında; işaret aileye ve korpusa göre değişiyor. Bizim −%10,6 ile −%11,9 arasındaki kaybımız, oradaki RLHF'li düşüşlerle (LLaMA-2 7B DC −%13,2; GPT-3.5 D3 DC −%10,3, NS −%9,6) **aynı büyüklükte**. Bizim kaybımız PPL artarken (wave1-findings tablosu) geliyor. Bu da Kuribayashi'nin "doğrunun altında" bulgusuyla aynı yönde.

### 3b. Aw, Montariol, AlKhamissi, Schrimpf vd. 2024 — COLM ([arXiv 2312.00575](https://arxiv.org/abs/2312.00575); tam metin okundu)

- **Ölçüt:** Davranışsal hizalanma = NS'de kelime surprisal'ı ile insan okuma süresi arasındaki Pearson r. 25 vanilla/IT model (T5, LLaMA aileleri).
- **Bulgu:** "Instruction-tuning generally does not improve behavioral alignment" (§5.1). Beyin (fMRI) hizalanması ise ≈%6 artıyor. Davranışsal hizalanma dünya bilgisi (p = 0,76), model boyutu (p = 0,31) ve NWP kaybı (p = 0,54; 0,21) ile ilişkisiz.
- **Önceden kayıt/replikasyon:** yok. ΔLL değil, çevrilemez.

### 3c. Post-training'in kalibrasyon/entropi etkisi (PPP ölçmüyor; mekanizma kanıtı)

- **GPT-4 Technical Report, OpenAI 2023 ([arXiv 2303.08774](https://arxiv.org/abs/2303.08774)), Figür 8:** MMLU alt kümesinde ECE pre-trained modelde **0,007**, post-trained (PPO) modelde **0,074**. "post-training hurts calibration significantly."
- **Kadavath vd. 2022 ([arXiv 2207.05221](https://arxiv.org/abs/2207.05221)), §3.3 / Figür 9:** RLHF politikaları naif hâliyle kötü kalibre. Sıcaklığı **T = 2,5** yapmak kalibrasyonu büyük ölçüde düzeltiyor (52B; MMLU, TruthfulQA).
- **Kirk vd. 2024, ICLR ([arXiv 2310.06452](https://arxiv.org/abs/2310.06452)):** RLHF, SFT'ye göre çıktı çeşitliliğini anlamlı biçimde azaltıyor.
- **Liu, Škrjanec & Demberg 2024, ACL ([arXiv 2311.09325](https://arxiv.org/abs/2311.09325)):** Yalnız sıcaklık ölçeklemesi Δllh'yi %14–89 değiştiriyor (§2 tablosu). Yani dağılımın keskinliği tek başına PPP'yi bizim etkimizden büyük ölçüde oynatabilir. Bu, kalibrasyon kaynaklı açıklamanın dışlanmasını zorunlu kılıyor (bkz. §4, madde 5).

### 3d. SFT/DPO/RLVR aşamalarını ayrı ayrı ölçen çalışma

**Bulunamadı.** Aramalar (OLMo/Tülu aşama checkpoint'leri × okuma süresi; RLHF/DPO × PPP) doğrudan bir aşama ayrıştırması getirmedi. En yakın çalışmalar §3a–3b. DPO'yu okuma verisiyle hizalama amacıyla kullanan çalışmalar var (ör. [arXiv 2410.13086](https://arxiv.org/abs/2410.13086), gaze4nlp 2025). Bunlar ters yönde çalışır: PPP'yi ölçmez, eğitim hedefi olarak kullanır. Literatürdeki IT kıyaslarının hiçbirinde önceden kayıtlı replikasyon ya da çift bazında GA bulunamadı.

---

## 4. "Küçük Ama Güvenilir Etki" Nasıl Savunulur?

**Kaynaklar (özetler okundu; tam metinler yayıncı engeli nedeniyle okunamadı):**

- **Funder & Ozer 2019, AMPPS ([doi 10.1177/2515245919847202](https://doi.org/10.1177/2515245919847202); Crossref özeti):** Etki büyüklüğü keyfî eşiklerle değil, iyi anlaşılmış kıyas noktaları ve somut sonuçlarla değerlendirilmeli. "Güvenilir kestirildiğinde" r = 0,05 "çok küçük ama uzun vadede potansiyel olarak önemli", r = 0,10 küçük, r = 0,20 orta, r = 0,30 büyük. r ≥ 0,40 büyük olasılıkla abartıdır.
- **Götz, Gosling & Rentfrow 2022, PPS ([ön baskı doi 10.31234/osf.io/hzrxf](https://doi.org/10.31234/osf.io/hzrxf)):** Karmaşık psikolojik olgular çok sayıda küçük etkiden oluşur. Öneriler: önceden kayıt, en küçük ilgi çekici etki büyüklüğünün (SESOI) önceden belirlenmesi, etkiyi bağlamına oturtmak.
- **Primbs vd. 2023, PPS ([doi 10.1177/17456916221100420](https://doi.org/10.1177/17456916221100420)) ve Anvari vd. 2023, PPS ([doi 10.1177/17456916221091565](https://doi.org/10.1177/17456916221091565)):** "Küçük etkiler önemlidir" genel bir gerekçe olamaz. Önem, **doğrulanabilir bir akıl yürütme zinciriyle** savunulmalı. Etki büyüklükleri mutlak değil, **göreli** terimlerle değerlendirilmeli.
- **Lakens 2017, SPPS ([doi 10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177); Europe PMC özeti) ve Lakens, Scheel & Isager 2018, AMPPS (ön baskı [doi 10.31234/osf.io/v3zkt](https://doi.org/10.31234/osf.io/v3zkt)):** Anlamsız sonuç "etki yok" demek değildir. TOST eşdeğerlik testi, SESOI'ye dayalı sınırlarla anlamlı bir etkinin varlığını reddetmeye izin verir. SESOI önceden belirtilmeli ve gerekçelendirilmelidir.
- **Vasishth, Mertzen, Jäger & Gelman 2018, JML ([doi 10.1016/j.jml.2018.07.004](https://doi.org/10.1016/j.jml.2018.07.004); arXiv ön baskı özeti [1702.00556](https://arxiv.org/abs/1702.00556)):** Psikodilbilimde düşük güçte anlamlılık filtresi, etki büyüklüğünü şişirir (Type M) ve replikasyon beklentisini aşırı iyimser yapar. Öneri: anlamlılık yerine kestirimin kesinliğine odaklanmak ve doğrudan replikasyon yapmak.

**Hakem itirazını kapatma listesi (en çok 8 madde):**

1. **Çift bazında GA ile birlikte raporla, yalnız p değeriyle değil.** DPO adımı için küme bootstrap %95 GA'sı ve permütasyon p değeri yan yana verilmeli. *(Vasishth vd. 2018; Shain vd. 2024 ve Wilcox vd. 2023 uygulaması.)*
2. **Etkiyi göreli olarak çerçevele: kayıp/Base PPP ve literatürdeki model farkları.** Ör. "DPO adımı Base PPP'nin ≈%11'i kadar; bu, aynı protokolde GPT-2 small→XL farkının (NS ≈%19, Dundee ≈%32) kabaca üçte biri ile yarısı arası". *(Primbs vd. 2023 göreli değerlendirme; Funder & Ozer 2019 kıyas noktası önerisi; sayılar §2.)*
3. **Aynı boru hattında bir iç kıyas noktası ekle** (ör. aynı aileden iki boyutun Base PPP farkı ya da OLMo-2 ile OLMo-3 Base farkı). Böylece göreli büyüklük dış literatürün farklı birim ve protokolüne bağlı kalmaz. *(Kaynaksız önerim.)*
4. **Önceden kilitli replikasyonu öne çıkar.** OneStop'ta iki ailede GA sıfırı dışlıyor. Literatürdeki IT kıyaslarının hiçbiri önceden kayıtlı replikasyon içermiyor (§3d). *(Götz vd. 2022 önceden kayıt önerisi; Vasishth vd. 2018 doğrudan replikasyon.)*
5. **Kalibrasyon/sıcaklık açıklamasını dışla.** T*-eşleştirilmiş PPP karşılaştırmasında DPO kaybının kalıp kalmadığını göster. Gerekçe: sıcaklık tek başına Δllh'yi %14–89 oynatıyor; post-training kalibrasyonu bozuyor. *(Liu vd. 2024; GPT-4 raporu Fig. 8; Kadavath vd. 2022.)*
6. **PPL karışıklığını dışla.** Base modellerin PPL–PPP doğrusuna göre konum ver. Bizim aşamalarda PPL artarken PPP düşüyor; ters ölçekleme literatürü ise artan PPL ile artan PPP bekler. *(Kuribayashi vd. 2024 yöntemi; Oh & Schuler 2023 log-doğrusal ilişki.)*
7. **SPR null'ı için SESOI + TOST ve MDE raporla.** SESOI'yi önceden gerekçelendir (ör. GECO/OneStop etkisinin bir kesri). MDE ≈ (1,96 + 0,84) × SE (%80 güç, α = 0,05 iki yönlü) ile "yokluk" ile "güç yetersizliği" ayrımını açıkça yap. *(Lakens 2017; Lakens vd. 2018; MDE formülü standart, kaynaksız önerim.)*
8. **Önem için doğrulanabilir mekanizma zinciri kur, "küçük etkiler de önemlidir" deme.** Zincir: DPO → $H(P)$ düşüşü (wave1) → surprisal profilinde göreli değişim → PPP kaybı. Bunu iki aile × çok korpus × duyarlılık varyantlarında aynı yönde göster. *(Anvari vd. 2023; Primbs vd. 2023.)*

---

## 5. Sentez: Bizim Etkimiz Literatüre Göre Nerede?

- **Birimler kısmen uyuşuyor.** Okur düzeyinde gözlem kullanan iki kaynak bizim birimimize kabaca çevrilebiliyor: Goodkind & Bicknell 2018 (eğitim verisi üzerinde) ve Oh & Schuler 2023 (log-RT, figürden). Ortalama RT kullananlar (Wilcox 2020/2023, Pimentel 2023, Kuribayashi 2024) ve standartlaştırılmış/r tabanlı ölçütler (de Varda & Marelli 2023, Aw vd. 2024) çevrilemiyor. Bunlarla yalnız göreli kıyas yapılabilir.
- **Mutlak kıyas (uyarılarla): (b) benzer aralıkta.** DPO kaybımız 0,23–0,37 ×10⁻³ nat/gözlem. Yayımlanmış iki model farkı aynı mertebede: LSTM ile en iyi n-gram arasındaki 0,18 ×10⁻³ (Goodkind & Bicknell 2018) ve NS'de GPT-2 small–XL arasındaki ≈0,30 ×10⁻³ (Oh & Schuler 2023). Dundee'deki ölçek farklarından (≈1,3–2,4 ×10⁻³) ise küçük.
- **Göreli kıyas: model-ölçeği farklarına göre daha küçük, IT etkilerine göre benzer.** ≈%9–12'lik kaybımız, ölçek kaynaklı farkların (≈%19–57) altında ve yerleşik "ters ölçekleme" farklarının yaklaşık üçte biri ile yarısı arasında. Kuribayashi vd. 2024'teki RLHF'li base→IT değişimleriyle (≈%10–13 düşüş) ise **aynı büyüklükte**. Sıcaklık ölçeklemesinin yarattığı oynamadan (%14–89) küçük.
- **Hüküm: (b) benzer aralıkta.** Etki, literatürde yayımlanmış ve tartışılmış model farklarının alt ucunda ama aynı mertebede. Model ölçeği farklarından küçük, IT farklarıyla eş büyüklükte. "Çok küçük" itirazına karşı en güçlü kanıtlarımız literatürde bulunmayan üç unsur: çift bazında GA, önceden kilitli replikasyon ve aşama ayrıştırması.
- **Belirsizlik:** Çevirilerin bir kısmı figürden okunmuştur. Protokoller farklıdır (eğitim verisi vs held-out, log-RT vs ham RT, GAMM/LME/OLS). Mutlak kıyas yalnız mertebe düzeyinde savunulabilir.

---

## Doğrulanamayanlar

- **Kuribayashi vd. 2024 PPP birimi/ölçeği:** Makalede ×10⁻³ ya da nat/bit belirtilmemiş. Mutlak değerler bizim birimimize çevrilmedi; yalnız göreli değişimler kullanıldı.
- **Oh & Schuler 2023 ΔLL değerleri:** Sayısal tablo yok; Figür 1'den kaba okundu (±%5–10). Aynı ekibin "two billion tokens" çalışmasındaki ([arXiv 2304.11389](https://arxiv.org/abs/2304.11389)) değerler de yalnız figürde; çıkarılmadı.
- **Kuribayashi vd. 2021 ΔLogLik değerleri:** Yalnız figürlerde; çıkarılmadı.
- **Shain vd. 2024 Figür 3 değerleri ve test kümesi N'si:** Gözlem başına çevrilemedi (SI okunmadı).
- **Wilcox vd. 2020/2023 değerleri:** Figürden kaba okundu.
- **Yayıncı tam metinleri** (Funder & Ozer 2019, Lakens vd. 2018, Götz vd. 2022, Anvari vd. 2023, Primbs vd. 2023, Vasishth vd. 2018): Yayıncı sayfaları otomatik erişimi engelledi. Yalnız özetler (Crossref/Europe PMC) ya da ön baskı özetleri okundu.
- **SFT/DPO/RLVR aşamalarını PPP üzerinde ayrı ölçen ve aranan 2025 tarihli herhangi bir çalışma:** Bulunamadı. "Hu & Levy prompting" çalışması okuma süresi ölçmediği için kapsam dışı bırakıldı; Cal-DPO kontrol edilmedi.
- **§0 ve §1b'deki ΔLL ≈ ½·kısmi ΔR² türetmesi:** Gauss–OLS varsayımına dayanan kaynaksız türetmedir; LME için yaklaşıktır.
