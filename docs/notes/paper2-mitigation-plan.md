# İkinci makale: kalibrasyon-korumalı post-training yöntemi (plan)

Tarih: 11 Aralık 2026 (F kararları). Durum: **plan; hiçbir GPU/Modal işi başlamadı.** Bu notta kişi/kurum adı yoktur (çift kör).

> **Sert kural (en üstte).** F'nin açık onayı olmadan hiçbir GPU/Modal işi başlatılmaz. Önce kod/doküman değişiklikleri, sıfır-GPU analizleri ve tahmini Modal maliyeti F'ye raporlanır; onay sonrası koşulur. Bu kural aşağıdaki ön kontroller için de geçerlidir.

İlgili dokümanlar: [research-plan.md](../research-plan.md) §8.2 Köprü A ve §8.3; [project-status.md](project-status.md); reçete, veri ve maliyet gerçekleri için [dpo-rerun-research.md](dpo-rerun-research.md) (bu nottaki reçete/veri/maliyet bilgisi oradan alınır; orada "doğrulanamadı", "kaynakta yok" ve "varsayım" diye işaretli maddeler burada da doğrulanmamış sayılır).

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

Sonra, ön test sonuçlarına bakılarak seçilir: ayrı bir yöntem makalesi (ACL / EMNLP / COLM) ya da TACL Köprü A.

- research-plan.md'deki CogSci kapsam kuralı: yöntem/benchmark makaleleri CogSci kapsamı dışıdır (§7.2, kapsam/triage maddesi).
- 9 aylık ARR/ACL-kilit kuralı (TACL ↔ ARR/ACL/EMNLP) research-plan.md §6.1'de TACL duyurusuna dayanarak anılıyor; **bu notun yazıldığı oturumda kaynaktan yeniden doğrulanmadı ve ayrı mekan kararından önce doğrulanmalı.**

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
- Doğrulanacaklar: §6 ve §7'deki tüm atıflar; 9 ay kilit kuralı (§4); olmes kurulumu ve non-inferiority marjı (henüz tanımlı değil).
