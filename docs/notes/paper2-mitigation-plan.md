# İkinci makale: kalibrasyon-korumalı post-training yöntemi (plan)

Tarih: 11 Aralık 2026 (F kararları). Durum: **plan; hiçbir GPU/Modal işi başlamadı.** Bu notta kişi/kurum adı yoktur (çift kör).

> **Sert kural (en üstte).** F'nin açık onayı olmadan hiçbir GPU/Modal işi başlatılmaz. Önce kod/doküman değişiklikleri, sıfır-GPU analizleri ve tahmini Modal maliyeti F'ye raporlanır; onay sonrası koşulur. Bu kural aşağıdaki ön kontroller için de geçerlidir.

İlgili dokümanlar: [research-plan.md](../research-plan.md) §2.4 (Makale 2) ve [arşivlenmiş sürüm](../archive/2026-12-12-research-plan-pre-restructure.md) §8.2 (F1 → TACL köprüsü, bugünkü adıyla F1-T1/T2/T3 + F1-M2a), §8.3; [project-status.md](project-status.md); reçete, veri ve maliyet gerçekleri için [dpo-rerun-research.md](dpo-rerun-research.md) (bu nottaki reçete/veri/maliyet bilgisi oradan alınır; orada "doğrulanamadı", "kaynakta yok" ve "varsayım" diye işaretli maddeler burada da doğrulanmamış sayılır).

## 1. Amaç

DPO/RLVR post-training sırasında şunları koruyan ya da geri getiren bir yöntem:

- dağılım kalibrasyonu (held-out NLL, ECE, distinct-n);
- insan okuma süresi uyumu (PPP), **görülmemiş (unseen) korpuslarda** değerlendirilir;

ve bunu **genel görev-benchmark performansını kaybetmeden** yapmak (olmes, alt-görev kırılımıyla; eşdeğersizlik değil *non-inferiority* marjı ile).

## 2. Kısıtlar

- **Bütçe/donanım.** 8×H100 tam-parametre 7B–8B DPO (koşu başına $340–$690; bkz. dpo-rerun-research.md maliyet tablosu, orada varsayım işaretli satırlar dahil) **bütçe dışıdır ve iptal edildi.** Bütün tasarım tek GPU'lu (1×A100 veya 1×H100) düşük bütçe bandına göre kurulur.
- Modal yalnız F'nin açık onayıyla (bkz. en üstteki kural).
- F1 (CogSci 2027) kritik yolunu geciktirmez; bu hat 1 Şubat 2027 sonrasıdır.

## 3. Modeller

Hedef 7B–8B modellerin **üç ailesi birlikte**: OLMo-2 7B, OLMo-3 7B, Tülü 3 8B. Küçük ölçekli ön deney modeli: OLMo-2-0425-1B (SFT + DPO + veri açık; dpo-rerun-research.md "Küçük pilot adayları"). 1B hattının tarifi 7B ile aynı değildir (LR, veri sürümü farklı); aşama etkisi için aynı-tarif kuralı gevşer.

## 4. Mekan

Sonra, ön test sonuçlarına bakılarak seçilir: ayrı bir yöntem makalesi (ACL / EMNLP / COLM) ya da F1'in TACL uzun versiyonu (F1-T1/T2/T3).

- research-plan.md'nin arşivlenmiş sürümündeki CogSci kapsam kuralı: yöntem/benchmark makaleleri CogSci kapsamı dışıdır (arşiv §7.2, kapsam/triage maddesi).
- 9 aylık ARR/ACL-kilit kuralı (TACL ↔ ARR/ACL/EMNLP) research-plan.md'nin arşivlenmiş sürümünde (§6.1) ve güncel §2.4'te TACL duyurusuna dayanarak anılıyor; **12 Ara'da kaynaktan doğrulandı: [tacl-venue-rules.md](tacl-venue-rules.md)** (yön ARR/ACL → TACL; ARR'ye eşzamanlı gönderim yasak).

## 5. Deney kombinasyonları (F tercih sırası B > C > A)

| Sıra | Kod | İçerik |
|---|---|---|
| 1. | **B** | OLMo-2-0425-1B tam-parametre **önleyici** DPO + 7B–8B'de sıfır-eğitim taban çizgileri ($T^*$ ve SFT–DPO ağırlık birleştirme/merging) **vs** kısa, 1×GPU post-DPO LoRA kurtarma adımı (500–2000 adım) |
| 2. | **C** | 1B tam-parametre DPO + 7B–8B'de bir alt kümede (30k–50k çift) kontrollü LoRA-DPO + sıfır-eğitim taban çizgileri ($T^*$ + merging) |
| 3. | **A** | Yalnız 7B–8B sıfır-eğitim taban çizgileri ($T^*$ + doğrusal / SLERP / katman-seçici merging) **vs** kısa 1×GPU post-DPO LoRA kurtarma |

## 6. Kayıp adayları

Literatür dayanakları F'nin verdiği haliyle kaydedilir; birincil kaynakla doğrulanmadı.

**Sıra düzeyi** (open-instruct önbelleğe alınmış referans hattıyla uyumlu; ek referans geçişi gerekmez, bkz. dpo-rerun-research.md "Entropi/KL terimi nereye eklenir"):
- RPO / DPO+NLL (Liu vd., 2024; Pang vd., 2024) (F tarafından verildi; birincil kaynakla doğrulanacak).
- Cal-DPO (Xiao vd., NeurIPS 2024) (F tarafından verildi; birincil kaynakla doğrulanacak).
- f-DPO (Wang vd., ICLR 2024; ileri-KL / JS) (F tarafından verildi; birincil kaynakla doğrulanacak).

**Token düzeyi:**
- Entropi tabanı (*entropy floor*): `concatenated_forward` içinde değişiklik gerekir (RCFT / CALM çizgisi) (F tarafından verildi; birincil kaynakla doğrulanacak).
- **KURAL:** yalnız 1B üzerinde 100 adımlık profil koşusunda çalışma süresi/VRAM sıçraması makul kalırsa dahil edilir. Maliyet aşırıysa üç ailede sıra düzeyi kayıplarla devam edilir.

## 7. Mekanizma arka plan kaynakları (verildiği gibi)

Hepsi (F tarafından verildi; birincil kaynakla doğrulanacak):
- likelihood displacement (Razin vd., 2025);
- squeezing effect (Ren & Sutherland, 2025);
- ortak-mod gizli kayma / common-mode hidden offset (ECHO, 2026).

## 8. Paralel ucuz ön kontroller (eğitimsiz; F1 kritik yolunu geciktirmemeli)

1. Yayımlanmış OLMo-2-0425-1B SFT ve DPO checkpoint'leri için GECO PPP: 1B ölçekte anlamlı bir DPO kaybı var mı?
2. Yayımlanmış 7B/8B SFT–DPO ağırlık birleştirme (merging) + GECO PPP + olmes ön kontrolü.

Tahmini süre ve Modal maliyeti F'ye ayrıca raporlanır. **F'nin onayı olmadan başlatılmaz** (bkz. en üstteki kural).

## 9. Bütçe ve açık işler

- Bütçe bandı: tek GPU (1×A100 / 1×H100). A100 yavaşlama çarpanı kaynaksız varsayımdır (dpo-rerun-research.md Açık soru 8); 1B'de 100 adımlık ölçümle kalibre edilebilir.
- Yeniden üretimde open-instruct commit'i sabitlenmeli (dpo-rerun-research.md Açık soru 6); bayrak adları sürüme göre değişiyor.
- Doğrulanacaklar: §6 ve §7'deki tüm atıflar; olmes kurulumu ve non-inferiority marjı (henüz tanımlı değil).
- İki ucuz ön kontrolün (1B GECO PPP; 7B/8B merging + PPP + olmes) süre/maliyet tablosu F'ye henüz sunulmadı.

## 10. Veri (11 Aralık 2026 sohbeti; veri adları dpo-rerun-research.md'den, oradaki doğrulanmamış işaretler geçerli)

Dört ayrı veri katmanı var.

1. **Eğitim verisi (tercih çiftleri).** Her aile kendi yayımlanmış DPO karışımıyla eğitilir; böylece "resmi DPO ile bizim DPO" kıyası temiz kalır.
   - OLMo-2 7B: `allenai/olmo-2-1124-7b-preference-mix` (~378k çift).
   - Tülu 3 8B: Tülu 3 tercih karışımı (~271k çift).
   - OLMo-3 7B: Instruct DPO verisi (~260k çift; tamamen off-policy, delta öğrenme).
   - 1B pilot: OLMo-2-0425-1B'nin açık DPO verisi.
   - Kombinasyon C: 7B–8B için bunların 30k–50k çiftlik alt kümesi.
   - Lisans: ODC-BY; veride üçüncü taraf model çıktıları var (ör. Gemma kullanım şartları).
2. **İnsan okuma verisi (PPP).** F1 korpusları; değerlendirme **görülmemiş korpusta** yapılır. Önerilen ayrım:
   - Geliştirme (yöntem seçimi, hiperparametre): yalnız GECO (ön kontroller zaten GECO'da; F1'deki en güçlü sinyal).
   - Kilitli test: Provo, MECO-EN, OneStop (göz takibi) ve ayrı raporlanan Natural Stories (SPR); Dundee gelirse ek test. Test korpuslarına en sonda bir kez bakılır.
3. **Kalibrasyon verisi (held-out NLL, ECE, distinct-n).** Mevcut `val_logits` seti 1636 konum, bu iş için küçük. Daha büyük bir held-out metin seti ve distinct-n için üretim istemleri seti gerekir. **Repoda yok.**
4. **Görev performansı.** olmes (model kartındaki görevler: MMLU, GSM8K, MATH, IFEval, BBH, DROP, PopQA, TruthfulQA, AlpacaEval, güvenlik), non-inferiority marjıyla. **Repoda yok.** AlpacaEval bir yargıç model (API) ister, yani ek maliyet.

**Açık kararlar (ön kontrollerden önce netleşmeli):**
- Korpus ayrımı: geliştirme = GECO, kilitli test = diğerleri (öneri; F onayı bekliyor).
- olmes görev alt kümesi: AlpacaEval yargıç maliyetiyle tam set mi, yargıçsız görevler mi.

## 11. Makale tanımı (kaba; 11 Aralık 2026 sohbeti)

- **Hedef:** DPO/RLVR sırasında kalibrasyonu ve insan okuma uyumunu (PPP) koruyan ya da geri getiren bir yöntem; görev performansını kaybetmeden (olmes, non-inferiority) ve tek GPU bütçesinde.
- **Hedeflenen iddia:** basit bir müdahale (sıra düzeyi kayıp ya da kısa LoRA kurtarma adımı) PPP'yi ve kalibrasyonu geri kazanır, benchmark'ı düşürmez; 1B pilot + üç ailede 7B–8B.
- **Tarz:** ML yöntem makalesi: kayıp fonksiyonu, ablation, sıfır-eğitim taban çizgileriyle ($T^*$, ağırlık birleştirme) kıyas, maliyet tablosu. Bilişsel ölçüt (PPP) yan fayda değil, birinci sınıf değerlendirme metriği.
- **Kaba başlık taslağı:** *Calibration-Preserving Preference Optimization: Keeping Language Models Human-Like Predictors Without Losing Task Performance*.

## 12. Makale 1 ↔ Makale 2 bağı

Makale 1 (F1, CogSci 2027) sorunu ve mekanizmasını gösterir; Makale 2 onu düzeltir. **H3 sonucu Makale 2'nin kayıp seçimini belirler:**
- kayıp kalibrasyon kaynaklıysa (global sıcaklık kapatıyorsa; OLMo-2 GECO'da öyle görünüyor) → entropi/sıcaklık tabanlı müdahale (entropi tabanı, Cal-DPO);
- yapısal kayma ise (sıcaklıkla giderilemeyen artık; OLMo-3 GECO'da öyle görünüyor) → dağılım/sıra koruyucu müdahale (f-DPO ileri-KL/JS, RPO/DPO+NLL, merging).
Bu ayrım $\Delta_{\text{matched}}$ eşleştirilmiş testi ve token-düzeyi sıra tanısı sonuçlanınca kesinleşir; iki ailenin farklı sonuç vermesi Makale 2 için "tek reçete yetmez" iddiasına da dönüşebilir (açık hipotez). Kesin sonuç (12 Ara, kuyruk sonrası; `outputs/temperature/matched_delta_results.csv`): OLMo-2 GECO DPO/RLVR $\Delta_{\text{matched}}$ ≈ 0 (p = 0,96 / 0,87; $T^*$ ızgara içinde) → kalibrasyon; OLMo-3 GECO DPO/RLVR −0,601 / −0,596 ×10⁻³ nat/gözlem, p = 0,0002 (ızgara içinde) → yapısal. OLMo-3 için yapısal/sıra koruyucu müdahale yönü güçlenir. Wave pre-3'teki Tanı A (entropi dilimli $T^*$) OLMo-3 artığını bağlama-bağlı kalibrasyon mu yapısal mı diye ayrıca sınar ([project-status.md](project-status.md) §5.8).

**Açık karar (F): Makale 2 kapsamı.**
- **3A:** tek kayıp + bileşen ablasyonu (tek yöntem, bileşenleri ablasyonla ayrıştırılır).
- **3B:** teşhis → iki reçete (kalibrasyon ailesi için bir reçete, yapısal ailesi için başka).
- **Karar (F, 12 Ara 2026): 3A.** 1B pilotuyla doğrulanır (tek bileşen her iki aileyi kurtarıyorsa sadeleştirilir); GPU/Modal işi F onayı olmadan başlamaz.
- **Saklanan alternatif: 3B** (F isteği: fikir değişirse kaybolmasın). Ne zaman dönülür: 1B pilotunda birleşik kayıp bir aileyi kurtarırken diğerinde bileşenler çatışıyorsa (ör. yapısal koruma kalibrasyonu bozuyorsa) ya da λ taraması bütçeyi aşıyorsa. Bilinen risk: "yeni algoritma değil, karar ağacı" itirazı; analiz/ampirik makale çerçevesine kayar.
