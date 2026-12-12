# DPO aşamasını SFT checkpoint'inden yeniden koşma: kaynak araştırması

Tarih: 2026-12-11. Yalnız birincil kaynak (Hugging Face kartları, arXiv, GitHub, Modal fiyat sayfası). Bu notta kişi/kurum adı yoktur (çift kör). "Kaynakta yok" = ilgili sayfa/depoda bulunamadı.

## Sonuç

Üç modelin DPO aşaması da `open-instruct` deposundaki `open_instruct/dpo_tune_cache.py` ile, SFT checkpoint'inden ve açık tercih veri kümesinden yeniden koşulabilir; her aşamanın betiği depoda duruyor (`scripts/train/tulu3/dpo_8b.sh`, `scripts/train/olmo2/dpo_7b.sh`, `scripts/train/olmo3/7b_instruct_dpo.sh`). Ortak tarif uzunluk-normalize DPO'dur (`dpo_norm`, β=5, 1 epoch, doğrusal LR, warmup 0.1, referans log-olasılıklar baştan önbelleğe alınır). Farklar yalnız LR (Tülü 5e-7, OLMo-2 1e-6, Olmo-3 1e-6), veri ve maksimum uzunluktur (2048 / 2048 / 16384). Tülü 3 8B için AI2 betiği "(almost) the exact command" diye açıkça "üreten komut" olarak etiketliyor; OLMo-2 7B ve Olmo-3 7B için depoda betik var ama "birebir üretir" iddiası kaynakta yok. Resmi 7-8B DPO maliyeti: yalnız Tülü 3 8B için açık GPU-saat var (10 saat x 8 H100 = 80 H100-saat); Modal H100 $4,29/sa ile yaklaşık $340 (A100-80GB $2,69/sa ile yaklaşık $215 ama A100 daha yavaş, bu yüzden gerçek maliyet daha yüksek olur). Olmo-3 7B Instruct DPO için GPU-saat kaynakta yok (yalnız 16 GPU yazıyor). Küçük pilot için OLMo-2-0425-1B (SFT + DPO + veri açık, depoda 1B DPO komutu var) en uygun aday; Tülü 3'ün 8B altı modeli yok. Kayıp fonksiyonuna entropi/KL terimi eklemek için kodda net bir nokta var (aşağıda): `dpo_utils.py::compute_loss` ve eğitim döngüsündeki `loss = losses.mean()` satırı; ancak entropi için logit'ler şu an yalnız forward fonksiyonları içinde var ve dışarı log-olasılık olarak çıkıyor.

## Model başına tablo

Kod referansı: `github.com/allenai/open-instruct`, `main` dalı, commit `2fb477b` (2026-12-10 tarihli; yerelde `git clone --depth 1` ile okundu). Depoda sürüm etiketi/release yok.

### Llama-3.1-Tulu-3-8B

| Alan | Bulgu | Kaynak |
|---|---|---|
| Girdi | `allenai/Llama-3.1-Tulu-3-8B-SFT` (taban `meta-llama/Llama-3.1-8B`) | https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B-DPO (2026-12-11 okundu) |
| Tercih verisi | `allenai/llama-3.1-tulu-3-8b-preference-mixture` | aynı kart; https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-8b-preference-mixture |
| Boyut | 271.409 çift (makale Tablo 15); HF kartı 272.898 (yaklaşık 273k satır, 941 MB). Çelişki: 1.489 çift fark, kaynak açıklamıyor | https://arxiv.org/abs/2411.15124 (v5, 14 Nisan 2025); HF veri kartı |
| Lisans | Veri: ODC-BY, alt kümeler farklı lisanslı, bazıları ticari değil. Model: Llama 3.1 Community License; Gemma ve Qwen çıktıları ayrıca kendi şartlarına tabi | HF kartları |
| Üretim | Karışım: on-policy (SFT modelinden bir yanıt, diğeri başka modelden) + off-policy havuz (yaklaşık 20 model: Mistral, Qwen2.5, Gemma 2, Llama 3/3.1, GPT-4o, Claude 3.5 Sonnet vb.). Yargıç GPT-4o-2024-08-06, 4 ölçüt, ortalama puan, en yüksek chosen / geri kalandan rastgele rejected. Makale: SFT-reused on-policy 19.444, off-policy 96.911 (toplam 8B mix 271.409 içinde) | Tülü 3 makalesi §5.2 |
| SFT'den fark | Aynı istemlerden kısmen (SFT-reused 116k) + WildChat, IF-augmented, UltraFeedback (cleaned) vb. yeni istemler. Yani tercih verisi SFT istemlerinin üst kümesi değil, karışım | makale Tablo 15 |
| Tarif | LR 5e-7, doğrusal, warmup 0,1, etkin batch 128, max uzunluk 2048, β=5, 1 epoch, uzunluk-normalize DPO (`dpo_norm`) | makale Tablo 20; HF kartı |
| Optimizer / referans | AdamW (`torch.optim.AdamW`, weight decay 0.0; makale optimizer'ı yazmıyor, kod yazıyor). Referans: SFT başlangıç modeli; log-olasılıklar baştan hesaplanıp önbelleğe alınır, referans model GPU belleğinde tutulmaz (makale §5.4.2; kod `build_reference_logprobs_cache`) | makale; `open_instruct/dpo_utils.py` |
| Kod | `scripts/train/tulu3/dpo_8b.sh`, `docs/tulu3.md`: "This is (almost) the exact command which produced Llama-3.1-Tulu-3-8B-DPO". Seed 8, DeepSpeed ZeRO-3, bf16, gradient checkpointing, `per_device=1, grad_accum=16`, `--use_slow_tokenizer` | GitHub depo; `docs/tulu3.md` |
| Tutarsızlık | `dpo_8b.sh` mason ile 4 node (32 GPU), `--num_processes 8`; `docs/tulu3.md` 1 makine x 8 süreç. Etkin batch 128 yalnız 8 süreçle çıkıyor. Ayrıca doküman 8B için `dpo_tune.py` yazıyor, depodaki betik `dpo_tune_cache.py` | `scripts/...dpo_8b.sh` vs `docs/tulu3.md` |
| Kaynak (GPU) | "The 8B DPO model is trained for 10 hours on 8 Nvidia H100 GPUs" | makale §5.4.1 |

### OLMo-2-1124-7B (Instruct hattı, DPO aşaması)

| Alan | Bulgu | Kaynak |
|---|---|---|
| Girdi | `allenai/OLMo-2-1124-7B-SFT`. Kart "OLMo-2-7B-1124-SFT" yazıyor, Hub ağacı "OLMo-2-1124-7B-SFT": adlandırma çelişkisi. Kart: 3 Ocak 2025'te post-train modeller pre-tokenization uyumsuzluğu nedeniyle yeniden eğitildi, eskiler `-preview` | https://huggingface.co/allenai/OLMo-2-1124-7B-DPO (2026-12-11) |
| Tercih verisi | `allenai/olmo-2-1124-7b-preference-mix` | https://huggingface.co/datasets/allenai/olmo-2-1124-7b-preference-mix |
| Boyut | HF görüntüleyici 378.341 satır (1,46 GB); kart metni 366,7k çift; makale: metinde 366,7k istem, Tablo 27 toplamı 377.743. Üç farklı sayı | HF kartı; https://arxiv.org/abs/2501.00656 (v3, 8 Ekim 2025) |
| Lisans | Veri ODC-BY-1.0 (alt kümeler farklı, bazıları ticari değil); model Apache 2.0, ayrıca Gemma Kullanım Şartları | HF kartları |
| Üretim | "On-policy" etiketli ama makaleye göre: yaklaşık 20 modellik havuz (Tablo 25; GPT-4o, Qwen2.5, Gemma 2, Mistral, Yi, Tülü 2 vb.; yalnız izinli lisanslı modeller) + bazı **geliştirme SFT modellerinden** on-policy örnekler. Yargıç GPT-4o-2024-08-06; binarizasyon Argilla yöntemi. Son SFT checkpoint'inden mi örneklendi: kaynakta yok | OLMo 2 makalesi §Instruct, Ek D |
| SFT'den fark | Aynı SFT istemleri (SFT-reused 117.025) + SFT IF 65.792, WildChat unused 84.105, UltraFeedback cleaned 60.816 vb. SFT karışımı `allenai/tulu-3-sft-olmo-2-mixture` (866.138 istem, 0225 sürümü) | makale Tablo 27 |
| Tarif | LR **1e-6** (7B için süpürülen 5e-7..1e-6 aralığında en iyi, makalede "♥ - 7B"); depo betiğinde β=5, `dpo_norm`, 1 epoch, max 2048, warmup 0,1, doğrusal, weight decay 0.0, `--add_bos`, `--use_slow_tokenizer False`. Makale batch/β/epoch yazmıyor ("kaynakta yok"); bunlar yalnız betikte | makale Ek D; `scripts/train/olmo2/dpo_7b.sh` |
| Etkin batch | Betikte `per_device=1`, `grad_accum=4`, 4 node ama `--num_processes 8`: 8 süreçle batch 32, 32 süreçle 128. Hangisi: kaynakta yok (belirsiz) | betik |
| Kod | `scripts/train/olmo2/dpo_7b.sh` mevcut. `docs/olmo2.md` yalnız 1B komutlarını veriyor; "7B için birebir üretir" iddiası yok; doküman "daha küçük modelleri öncelikli" diyor | GitHub depo |
| Kaynak (GPU) | `docs/olmo2.md`: "DPO: 2 hours, 1 H100 node" (hangi model belirsiz; sayfa yalnız 1B komutlarını içerdiğinden büyük olasılıkla 1B). 7B GPU-saat: makalede ve depoda kaynakta yok | `docs/olmo2.md` |

### Olmo-3-7B-Instruct

| Alan | Bulgu | Kaynak |
|---|---|---|
| Girdi | `allenai/Olmo-3-7B-Instruct-SFT` (taban `allenai/Olmo-3-1025-7B`) | https://huggingface.co/allenai/Olmo-3-7B-Instruct (2026-12-11) |
| Tercih verisi | Dolci Instruct DPO. HF'de `allenai/dolci-3-instruct-dpo-with-metadata` (kartta bu bağlantı), sayfa başlığı `Dolci-Instruct-DPO`; makalede `Dolci-Instruct-DPO-7B` bağlantısı da görünüyor. Aynı veri mi: doğrulanmadı | https://huggingface.co/datasets/allenai/dolci-3-instruct-dpo-with-metadata; arXiv 2512.13961 |
| Boyut | ~260k çift (259.922 dosya satırı, 810 MB); makale Tablo 48: 260K | HF veri kartı; https://arxiv.org/abs/2512.13961 (v2) |
| Lisans | Veri ODC-BY; model Apache 2.0 | HF kartları |
| Üretim | **Off-policy / delta öğrenme.** 125k Qwen3-32B (chosen) vs Qwen3-0.6B (rejected) heuristik çift; 125k GPT-yargıçlı "delta-aware" çift (GPT-4.1 yargıç, en kötü yanıt rejected); 10k çok-turlu (5k synthetic-context + 5k self-talk). Sohbet/çok-turlu altkümelerde chosen-rejected uzunluk farkı 100 token ile sınırlı. SFT modelinden örnekleme (on-policy) tarif değil | Olmo 3 makalesi §5.3 |
| SFT'den fark | İstem havuzu Dolci Instruct SFT istemleri + OLMo-2 7B tercih verisinden DaringAnteater ve UltraFeedback altkümeleri; DPO seti SFT'den yalnız istem kaynağını paylaşıyor | makale §5.3.2 |
| Tarif | LR **1e-6**, β=5, 1 epoch, 260K çift, doğrusal LR, warmup 0,1, batch 128, max uzunluk **16K**, 16 GPU, uzunluk-normalize DPO (makale denklemi: log oranları |y| ile bölünmüş) | makale Ek A.6.2 Tablo 48 |
| Optimizer / referans | Referans: başlangıç SFT politikası (makale); optimizer makalede kaynakta yok, kodda AdamW | makale; kod |
| Kod | `scripts/train/olmo3/7b_instruct_dpo.sh` + `scripts/train/olmo3/README.md` ("we used the following scripts to train our models"; Beaker/W&B bağlantıları ve commit `2fd104e` verilmiş). DPO ve RL open-instruct'ta, SFT OLMo-core'da | GitHub depo |
| Tutarsızlıklar | Betik 4 node x 8 GPU (32 GPU), `grad_accum=4` (32 GPU ile batch 128); makale Tablo 48 16 GPU diyor. Betikte `--loss_type/--beta/--num_epochs` yok, depo varsayılanlarına (`dpo_norm`, β=5, `num_epochs=1`) dayanıyor; bu varsayılanlar `main`'de, makaledeki commit'te aynı mı kaynakta yok. Betikte SFT girdisi yerel bir Weka yolu (genel HF checkpoint'i `allenai/Olmo-3-7B-Instruct-SFT` olarak ayrıca duruyor; ikisinin aynı olduğu doğrulanmadı) | betik; makale |
| Kaynak (GPU) | Tablo 48 başlığı "GPU hours assume H100" diyor ama GPU-saat satırı yok; DPO için yalnız genel ifade: tam LR süpürmesi ~18 saat, iş başına 64 GPU (32B hattı bağlamı) | makale §Compute |

### Ortak kod gerçekleri (depo, `2fb477b`)

- DPO betiği: `open_instruct/dpo_tune_cache.py` (Accelerate + DeepSpeed); aynı dizinde OLMo-core tabanlı yeni `open_instruct/dpo.py` ve `olmo_core_train_modules.py` de var. Ana sayfa README yalnız `dpo.py`'yi anıyor, eski betikler `dpo_tune_cache.py` kullanıyor; sürüm kayması riski.
- Kayıp: `open_instruct/dpo_utils.py` içinde `DPOLossType` (`dpo`, `dpo_norm`, `simpo`, `wpo`); varsayılan `loss_type=dpo_norm`, `beta=5.0`. `dpo_norm` = `average_log_prob=True` (token ortalaması); referans log-olasılıklar `build_reference_logprobs_cache` ile bir kez hesaplanır.
- Optimizer: `torch.optim.AdamW` (dpo_tune_cache.py), weight decay parametre grubuna göre.
- Bayrak adları sürüme göre değişiyor (`--loss_type`/`--beta` eski betikler, `--dpo_loss_type`/`--dpo_beta` OLMo-2 dokümanı); hangi commit'te hangisi geçerli: kaynakta yok, koşmadan önce `--help` ile doğrula.
- Lisans: depo Apache-2.0.

### Entropi/KL terimi nereye eklenir (yalnız kod okuması, deney yok)

- `open_instruct/dpo_utils.py`, `compute_loss` (satır 647) `dpo_loss`'u çağırıp `(losses, chosen_rewards, rejected_rewards)` döndürüyor; `dpo_loss` (satır 525) ham sigmoid kaybını burada hesaplıyor. Sıra düzeyinde bir ek terim (örn. chosen log-olasılığına NLL/SFT regülarizasyonu ya da `policy_logps - ref_logps` farkından türeyen KL yaklaşığı) buraya ya da döngüde eklenir. `ref_logps["chosen_logps"]` ve `["rejected_logps"]` önbellekten gelir, yani sıra düzeyinde KL yaklaşığı için ek referans geçişi gerekmez.
- Eğitim döngüsü: `open_instruct/dpo_tune_cache.py` satır 566-584: `losses, ... = dpo_utils.compute_loss(...)`, `loss = losses.mean()`, ardından `if args.load_balancing_loss: loss += weight * aux_loss`, sonra `accelerator.backward(loss)`. Bu, kayba ek terim eklemek için depodaki hazır kalıp. OLMo-core yolu: `open_instruct/olmo_core_train_modules.py` satır 191-209 aynı kalıp.
- Token düzeyinde entropi için: logit'ler `concatenated_forward` (`dpo_utils.py` satır 828 sonrası, ~862-869) içinde var, ama fonksiyon yalnız sıra düzeyinde `chosen_logps, rejected_logps, aux_loss` döndürüyor (`calculate_per_token_logps` sonrası toplanıyor). Entropi (ya da token düzeyinde KL) için bu fonksiyonun dönüşünün genişletilmesi gerekir. Token düzeyinde referans KL ise önbellek yalnız sıra düzeyinde log-olasılık sakladığı için önbelleğin de genişletilmesi demek. Bu iki işi gerektiren kod değişikliği; kaynakta hazır bayrak yok (`label_smoothing`, `gamma_beta_ratio`, `load_balancing_*` dışında).

## Maliyet hesabı

Fiyat: https://modal.com/pricing (2026-12-11 okundu; sayfada açık tarih yok, "© Modal 2026" ve Eylül 2026 faturalama değişikliği notu var). Saniye başı: A100-80GB $0,000747 (=$2,69/sa), H100 $0,001192 (=$4,29/sa), L4 $0,000206 ($0,74/sa); saatlik değerler 3600 ile çarpılarak hesaplandı, sayfada saatlik rakam yok. Fiyat, bu gözlem anının fiyatı; sayfa güncelleniyor olabilir.

| Model | Dayanak | GPU-saat (H100) | Modal H100 $4,29/sa | Not |
|---|---|---|---|---|
| Tülü 3 8B | 10 sa x 8 H100 (makale, **raporlanan**) | 80 | ~$343 | Tek raporlanan 7-8B değer |
| OLMo-2 7B | Varsayım: Tülü 3 8B'ye çift sayısıyla orantılı: 80 x 377.743 / 271.409 | ~111 | ~$478 | **Varsayım** (benzer model boyutu, 2048 uzunluk); kaynakta rapor yok |
| Olmo-3 7B Instruct | Varsayım: Tülü ölçeğinin 1x ile 2x'i arası (260K çift, ama max uzunluk 16K, ortalama uzunluk artmışsa daha yavaş) | 80-160 | ~$343-$686 | **Varsayım**; paper GPU-saat vermiyor, yalnız 16 GPU |
| OLMo-2 1B | `docs/olmo2.md`: 2 sa x 8 H100 (model belirsiz, büyük olasılıkla 1B) | 16 | ~$69 | Rapor var ama model eşlemesi doğrulanamadı |

A100-80GB ($2,69/sa) için: aynı iş H100'e göre daha uzun sürer; çarpanı kaynakta yok. Varsayım olarak A100 için 2-3x yavaşlama ve $2,69/sa kullanılırsa Tülü 3 8B eşdeğeri 160-240 A100-sa = ~$430-$646, yani H100'den ucuz değil. Bu çarpan **benim varsayımım**, kaynaklı değil. Yeniden koşma için 8 GPU ve DeepSpeed ZeRO-3 gerekir (7-8B tam fine-tune AdamW durumu tek 80 GB karta sığmaz; bu çıkarım model boyutundan, kaynakta doğrudan test yok).

Kaba aralık (tek koşu, hiperparametre süpürmesiz, SFT kanalını ve değerlendirmeyi hariç): Tülü 3 8B yaklaşık $340-$650, OLMo-2 7B yaklaşık $480-$700, Olmo-3 7B yaklaşık $340-$690 (H100 odaklı). Önbellek (referans log-olasılık) geçişi ve değerlendirme ekstradır; Olmo-3 makalesi LR süpürmesinin ve değerlendirmenin toplam post-train süresinde büyük pay aldığını söylüyor. Ayrıca makalelerde tüm hat Ai2'nin Beaker/Jupiter kümelerinde koşulmuş; Modal'da `accelerate`/DeepSpeed çok-node koşusu için ek mühendislik var (kaynakta yok).

## Küçük pilot adayları

| Aday | Durum | Kaynak |
|---|---|---|
| **OLMo-2-0425-1B** (`allenai/OLMo-2-0425-1B-SFT` → `-DPO`) | SFT ve DPO checkpoint'leri HF'de, Apache 2.0, DPO verisi `allenai/olmo-2-0425-1b-preference-mix` (378.301 satır, ODC-BY-1.0, kart: büyük kısmı on-policy, Tülü 3 Personas IF kısmı GPT-4o üretimi ve on-policy değil). Depoda 1B DPO tam komutu (`docs/olmo2.md`): LR 2,5e-6, β=5, `dpo_norm`, 1 epoch, max 2048, 8 GPU, batch 8 x 2 grad_accum. Yani 7B tarifiyle aynı kayıp ve β, LR farklı | https://huggingface.co/allenai/OLMo-2-0425-1B-DPO ; https://huggingface.co/allenai/OLMo-2-0425-1B-SFT ; https://huggingface.co/datasets/allenai/olmo-2-0425-1b-preference-mix ; `docs/olmo2.md` |
| Ara checkpoint'ler | Kartlar `revision="step_200"` gibi ara checkpoint'ler diyor; bunlar RLVR eğitiminden (her 20 adım). DPO ara checkpoint'leri: kaynakta yok (doğrulanmadı) | OLMo-2-0425-1B-SFT / -DPO kartları |
| Tülü küçük modeller | Tülü 3 yalnız 8B, 70B, 405B; 1-3B Tülü 3 modeli kaynakta yok | Tülü 3 makalesi / HF koleksiyonu |
| Olmo-3 küçük | Kartta yalnız 7B ve 32B | https://huggingface.co/allenai/Olmo-3-7B-Instruct |
| 1B hattı notu | 1B SFT'si 0425 sürümü, SFT verisi `tulu-3-sft-olmo-2-mixture-0225`; 7B SFT'si 1124 sürümü, farklı veri sürümü. 1B pilot tarifi "aynı tarif" değil (LR 2,5e-6, farklı veri); araştırma sorusunda aşama etkisi için aynı-tarif kuralı gevşer | kartlar; `docs/olmo2.md` |

## Açık sorular

1. OLMo-2 7B DPO etkin batch: betik 8 süreç mi 32 süreç mi koştu (batch 32 mi 128 mi)? Makale batch/β/epoch yazmıyor.
2. OLMo-2 7B DPO için GPU-saat: kaynakta yok; `docs/olmo2.md`'deki "2 sa/1 node" hangi modele ait?
3. Olmo-3 7B Instruct DPO GPU-saat: Tablo 48'de satır yok. Betik 32 GPU, tablo 16 GPU; hangisi doğru?
4. `dolci-3-instruct-dpo-with-metadata` ile `Dolci-Instruct-DPO` / `Dolci-Instruct-DPO-7B` aynı veri mi; 259.922 satırın makaledeki 260K ile eşleşmesi doğrulanmadı.
5. OLMo-2 7B tercih verisindeki on-policy örnekler son SFT checkpoint'inden mi geliyor (makale "development SFT models" diyor)? Tülü 8B için de aynı soru geçerli: on-policy kısım 19.444 çift, SFT checkpoint'ine bağlı.
6. Depo `main`'i bayrak adlarını ve varsayılanları değiştirmiş olabilir (`dpo_tune_cache.py` vs yeni `dpo.py`); yeniden üretimde makaledeki commit'e sabitlemek gerekir. Olmo-3 için commit `2fd104e` README'de verilmiş; Tülü 3 / OLMo-2 için commit kaynakta yok.
7. Modal fiyat sayfası tarihsiz; gerçek koşu öncesi canlı sayfadan yeniden doğrula.
8. A100 yavaşlama çarpanı (2-3x) kaynaksız bir varsayım; küçük bir ölçümle (1B DPO, 100 adım) kalibre edilebilir.
