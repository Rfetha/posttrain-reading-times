# F1 Wave 2 (Faz 3 + Faz 4: WP3.1–WP4.4) Uygulama Planı

> ## ⏸ Park / devam promptu (12 Aralık 2026; Görev 17 Adım 1–2 sonrası güncellendi)
>
> **Durum.**
> - Dal `feat/wave2-faz3-4`. Otoritatif devam kaynağı: git-dışı iş günlüğü `.superpowers/is-gunlugu.md` ("İLK DEVAM ADIMI" bölümü) ve teknik ledger `.superpowers/sdd/2026-12-10-f1-wave2-implementation/progress.md`.
> - 11 Ara'da biten: yan işler (T_eq kök kenar durumu `bbe1e71`, Julia cache anahtarı `6fcf4fa`, stil `90fef0b`); keşif $\theta_{33}$ = 1.0297e-4 nat/gözlem (`outputs/contrasts/discovery_theta33.json`, Kilit 1'e `eeedf9e`); tam softmax kararı; ertelenen minor bulgular `project-status` §9'da (`0ee1eb7`); Görev 12 kutuları (`5148857`).
>
> **Biten görevler:**
>
> | Görev | Durum | Kanıt |
> |---|---|---|
> | 10 Adım 1, 2, 4 | ✅ | önceki oturum |
> | 11 Kilit 1 | ✅ | `a7fce07`; Açıklama notu 1 (OneStop makale anahtarı, 123 dışlanan okuma) `53059e0` |
> | 12 | ✅ | `contrasts.py`: Paule–Mandel + HK ($q^*$), üç sonuç (*small telescopes*), mutlak TOST Δ = 0.13e-3; Adım 6: $\theta_{33}$ = 1.0297e-4 |
> | 13 Tülu 3 kaydı | ✅ | BOS 128000, tek-BOS testi, Colab/Modal işçi CLI'si |
> | 14 OneStop | ✅ | 180 okur, 30 makale (`b<batch>a<article_id>`), 324 metin, 396.343 `first_pass` gözlemi |
> | 15 Modal çıkarımı | ✅ | 28 Parquet + 4 `val_logits.npz` (`outputs/replication/`); manifest SHA ve satır sayıları eşleşiyor; Wave 1'in 40 dosyası değişmedi |
> | 16 Kilit 2 | ✅ | F onayı, `b4e3dab` (12 Ara) |
> | 17 Adım 1–2 | ✅ | 28 hücre `n_failed_folds = 0`; OneStop kolları replike etti, Tülu 3 kolu belirsiz, H3-R tanımsız (`outputs/replication/lme_cv/`, `outputs/replication/contrasts/`) |
> | 18 Keşifsel ekler | ✅ | `outputs/extras/` (4 CSV); GECO oranı 0.48/0.59; meta-tahmin $k=3$ anlamsız |
>
> **Görev 10 Adım 3 durumu (12 Ara).** Tamam: kuyruk taraması 25/25 işlendi, birleştirme ve $\Delta_{\text{matched}}$ testi yapıldı (`53a2d22`, `324457e`), `h3_matrix_report.md` üretildi.
>
> **Açık karar ve notlar.**
> - **Özel token ölçütü.** Ölçülen 8 çıktı kimliği: `<pad>` (128256) + 7 dolgu satırı (128257–128263, `pad_to_multiple_of=8`) (11 Ara düzeltmesi: sohbet işareti değildir). F'nin kararıyla (10 Ara) eşik, token başına **ortalama** < 1e-5 olarak uygulanır.
>   - Ortalama: SFT 4,1e-6, DPO 4,5e-6, RLVR 4,4e-6; hepsi eşiğin altında.
>   - Maksimum: 2,9e-4, 3,4e-4, 3,6e-4. LME'ye giren konumlarda da ($word\_id \ge 2$) maksimum 1,3–3,6e-4.
>   - Etki: surprisal'da ≤ 3,6e-4 nat.
>   - Durum: `wave2-findings.md` §8.2'ye işlendi. Maskeleme + yeniden koşu seçeneği açık (~1 GPU-saati); F isterse.
> - **Görev 19'un hafif kısmında eksik kalan.** Scratchpad brifingi (`f1-proje-durumu.md`) güncellenmedi. Scratchpad yeniden başlatmada silinebilir; Görev 19'da yeniden yazılır.
> - **Ertelenen minor bulgular.** Ledger'daki "minor (deferred)" satırları; final review'da ele alınır.
>
> **Devam sırası.**
> 1. ~~Sıcaklık koşusu, kuyruk taraması, H3 dokümanları~~ ✅ (12 Ara).
> 2. ~~Görev 16: Kilit 2~~ ✅ (`b4e3dab`).
> 3. ~~Görev 17 Adım 1–2~~ ✅ (12 Ara). Adım 3: Tülu sıcaklık koşusu ⏳ sürüyor; sonuçlar yalnız betimleyici raporlanır (H3-R tanımsız).
> 4. ~~F'nin makale kararları~~ ✅ (12 Ara): başlık *Preference and Reward Optimization Weakens Surprisal's Fit to Eye Movements*; Tülu kolu sunumu; faz yapısı (aşağıda). Hakem riskleri: `project-status.md` §7.
> 5. **Wave 2 kapanışı (F kararı, 12 Ara faz yapısı):** Tülu H3 (Görev 17 Adım 3, şu an koşuyor) → Görev 19 (kapılar, çift kör, temizlik, notlar; 12 Ara durumu: `ruff`/`mypy`/`mypy scripts`/`pytest -m julia` yeşil, eski kırık test `d054605`, çift kör `d9af495`; kalan: tam `pytest`, temizlik, Tülu H3 dokümanı) → final whole-branch review (başladı) → `main`'e PR (merge kararı F'nin).
> 6. **Wave pre-3** (eski adı "Wave 3 (Faz 5)"; yazım öncesi her şey %100; çıkış kriteri "yalnız yazmak kaldı"): P1 BH-FDR + Holm · P2 yapı analizi (WP5.1) · P3 Tanı A · P4 Tanı B · P5 nihai figür/tablo (WP5.3) · P6 sayı kaynağı · P7 LaTeX altyapısı · P8 açık kararlar · P9 kapanış. Ayrıntı: `research-plan.md` §2.2.
> 7. **Wave 3** (yazım, WP6–WP8): CogSci 6 sayfa v1.0, sonunda makale complete. Sonra v1.x (hakem ekleri, TACL, Makale 2).
>
> **Değişmeyen kurallar.**
> - Çift kör: yazar, kullanıcı adı ve `/home/` hiçbir dosyada yer almaz.
> - Commit'lerde ajan imzası yok.
> - Ezilmeyecek dizinler: `data/processed/*` ve `outputs/{inference,validation_logits,pilot,lme_cv,temperature}/`.
> - Kilit 2 commit'lenmeden `outputs/replication/lme_cv/` oluşturulmaz ve replikasyon PPP'si hesaplanmaz.
> - Modal/Colab işi ancak maliyet tahminiyle sorulup onay alındıktan sonra başlatılır.
> - Alt ajanlar `model: sonnet` ile çalışır.

> **Ajan çalışanlar için:** ZORUNLU ALT-BECERİ: Bu planı görev görev uygulamak için `subagent-driven-development` kullanın. Adımlar takip için onay kutusu (`- [ ]`) sözdizimini kullanır.  
> **Seçili Yürütme Modu:** `subagent-driven-development` (kullanıcı tarafından onaylanıp kilitlendi; `feat/wave2-faz3-4` dalında yürütülüyor). **Durum (10 Ara 2026):** Görev 1–9 tamam; Görev 10 sıcaklık koşusunu bekliyor; Görev 11–19 (10 Ara kararlarıyla eklenen genişletme) sırada.

**Amaç:** Wave 2'yi (WP3.1–WP3.3 & WP4.1–WP4.4) uçtan uca uygulamak, test etmek ve çalıştırmak: istatistiksel modelleme ve gruplu CV boru hattı (`lme_cv.py` + durumsuz Julia `MixedModels.jl` Arrow batch worker), veri sızıntısız nested-CV sıcaklık ölçeklemesi ve çift-yönlü eşit-PPL kalibrasyonu (`temperature.py` + hedefli Modal kuyruk taraması kancası), kelime düzeyinde dilbilimsel/sözdizimsel ön etiketleme (`linguistics.py`), ardından tüm Wave 2 çıktıları, Kapı 1 tanıları ve H3 raporunun üretilmesi.

**Mimari:** Tüm veri temizliği, Wave 1 denetim kalkanları (GECO 500-kelime bloklama, MECO-EN `rt_go_past <= 0` → `NaN`, `n_subtokens == 0` ve `prev_has_non_alpha` satırlarını dışlayan stimulus sıralı spillover), gruplu CV bölmeleri, saf Python panel OLS arka ucu (`fit_panel_within_ols`), `val_logits.npz` sürekli kalibrasyonu, küme *bootstrap*/permütasyon çıkarımı ve `en_core_web_trf`/Natural Stories gold UD etiketlemesi `src/posttrain_rt/` altındaki Python modüllerinde yaşar. Julia `MixedModels.jl` ise yalnızca Arrow IPC (`frame.arrow`, `obs_loglik.arrow`) ve `jobs.json` üzerinden durumsuz bir batch CLI worker (`src/posttrain_rt/julia/fit_lme.jl`) olarak çalışır; böylece sıfır-kopya hızı, `julia -t auto` paralelliği ve SHA-256 manifest devamlılığı korunur.

**Teknoloji Yığını:** Python 3.12 (`<global_venv>`), Pandas, PyArrow (IPC + Parquet), NumPy, SciPy (`minimize_scalar`, `brentq`), scikit-learn (`GroupKFold`), spaCy `3.8.18` + `spacy-transformers` + `en_core_web_trf`, Julia 1.11+ LTS (`MixedModels`, `Arrow`, `DataFrames`, `JSON3`, `StatsModels`, `GLM`, `Distributions`), Modal (`modal_runner.py`), `pytest`, `ruff`, `mypy`.

**Tasarım Dokümanı:** [docs/superpowers/specs/2026-12-10-f1-wave2-design.md](../specs/2026-12-10-f1-wave2-design.md)

---

## Küresel Kısıtlar (Global Constraints)

- **Python ortamı:** Yalnızca mevcut `<global_venv>` ortamını kullan (kullanıcı tarafından onaylı: `spacy-transformers` + `en_core_web_trf` + Julia 1.11+ LTS + `julia_env/`). Asla yeni bir Python `.venv` oluşturma.
- **Salt-okunur Wave 1 değişmezliği:** `data/processed/{corpus}_{rt,texts,passages}.parquet`, `outputs/inference/`, `outputs/validation_logits/` ve `outputs/pilot/` dosyalarına asla dokunma/üzerine yazma.
- **GECO bloklama:** `geco_block_size = 500`, `geco_min_tail_block = 100` (`< 100` kelimelik son kuyruğu bir önceki bloğa birleştir); `is_block_initial_2` her bloğun ilk 2 kelimesini düşürür (Provo, MECO-EN ve Natural Stories için `group_id = text_id`).
- **Wave 1 denetim kalkanları:** `rt_metric == "go_past"` iken MECO-EN `rt_go_past <= 0` → `NaN`; stimulus sıralı $w_{i-1}, w_{i-2}$ spillover'ı `n_subtokens == 0` satırlarını atlar; `exclude_prev_non_alpha = True` bayrağı `prev1_has_non_alpha` veya `prev2_has_non_alpha` `True` olan hedefleri düşürür; `min_rt_ms = 50.0`, `max_rt_ms_first_pass = 3000.0` (`natural_stories` SPR dahil), `max_rt_ms_late = 10000.0` (yalnız göz takibi 3 korpusundaki `go_past` / `total` için).
- **Sızıntısız CV ve standardizasyon:** Sürekli yordayıcılar her katmanın yalnızca `train` bölmesi üzerinde z-skorlanıp `test`'e uygulanır; `surp_sq = z_surp ** 2`; `seed = 42`.
- **Julia çözücü ve çıkarım:** `MixedModels.fit(MixedModel, ...)` ML (`REML=false`, `BOBYQA`, `maxfeval=10000`); `GeneralizedLinearMixedModel(..., Bernoulli(), LogitLink(); fast=true)`; *subject-conditional Gaussian logLik* (`allow.new.levels=TRUE`); `B = 2000` küme *bootstrap*, `B = 5000` küme işaret-permütasyonu.
- **Sıcaklık ölçeklemesi:** `n_inner_splits = 5`; beraberlik toleransı `1e-9` nats/kelime (`1.00`'a en yakın `T` seçilir); dış katmanların `>= %50`'si `min`/`max` aday `T`'ye çarparsa `boundary_hit = "low"|"high"|"none"`; kuyruk taramaları yalnızca `outputs/temperature/tail_scans/{family}/{stage}/{corpus}_{side}.parquet` altına yazılır.
- **Dilbilim:** `freq_quartile` ve `entropy_bin_*` sütunları `{corpus}_texts.parquet` içindeki geçerli benzersiz kelimeler (`n_subtokens > 0 & ~has_non_alpha`) üzerinden boşluklanabilir `"Int8"` (`pd.Int8Dtype`) tipinde üretilir; `has_non_alpha` veya `n_subtokens == 0` satırları `<NA>`/`NaN` olarak maskelenir.
- **Kalite kapıları:** `<global_venv>/bin/pytest`, `<global_venv>/bin/pytest -m julia`, `<global_venv>/bin/ruff check . scripts`, `<global_venv>/bin/mypy`, `<global_venv>/bin/mypy scripts`.
- **Çift kör hijyen:** Kod, manifest, CSV, Markdown veya hata mesajlarının hiçbirinde yazar adı, kullanıcı adı veya mutlak ev dizini yolu (`/home/...`) yer almaz.

## İnceleme Odağı (Review Focus)

1. **Katman-içi z-skorlamada sıfır varyanslı yordayıcı veya test katmanı sızıntısı:** Eğitim katmanında sabit değerli (`std == 0`) bir yordayıcı varsa z-skorlama `NaN` üretmeden `1.0` bölenine düşmeli ve `test` satırlarını değiştirmek `train` ölçekleme parametrelerini asla etkilememelidir → **Görev 2** & **Görev 3** testleriyle sabitlenir.
2. **`solve_common_reachable_ppl` içinde darboğaz aşama $s^*$ teğetsel minimumu:** $s^* = \arg\max_s \min_T \text{PPL}_s(T)$ aşamasında $\text{PPL}_{s^*}(T) - \text{PPL}_{\text{common}} = 0$ eğrisi işaret değiştirmeden sıfıra teğet değer; bu noktada `brentq` çağrılmamalı, doğrudan $T_{\text{NLL}, s^*}^*$ atanmalıdır → **Görev 7** testiyle sabitlenir.
3. **Kısmi Julia batch hatası veya tekil (`singular`) `M1_rs` katmanı:** `jobs.json` içindeki tek bir çökmüş veya tekil katman tüm batch'i durdurmamalı ve toplu PPP ortalamasına `NaN` sızdırmamalıdır; başarısız katmanlar dışlanıp `n_failed_folds` ile sayılmalı, tekil katmanlar `n_singular_folds` ile bayraklanmalı ve mutlak yollar temizlenmelidir → **Görev 4** testiyle sabitlenir.
4. **Çift katman sayısında `>= %50` sınır beraberliği ve çift `_low`/`_high` kuyruk birleşimi:** Çift sayıda katmanda `5/10` katman `2.50` seçerse `boundary_hit="high"` tetiklenmeli; hem `_low` hem `_high` kuyruk Parquet'leri yüklenirken Wave 1'in 21-$T$ Parquet'iyle birbirinin üzerine yazmadan temizce birleşmelidir → **Görev 6** & **Görev 7** testleriyle sabitlenir.
5. **GECO üç-nokta/boşluklu birleşik tokenlar ve boşluklanabilir `"Int8"` Parquet gidiş-dönüşü:** `again...after` veya `"Yes"" ...his` gibi tokenlar komşu geçerli kelimelerin `spaCy` ofset eşlemesini bozmamalı, kendileri maskeli (`spacy_align_ok=False`, `spacy_dep_len=NaN`) kalmalı ve `"Int8"` `<NA>` sütunları Parquet yazıp okumada korunmalıdır → **Görev 9** testiyle sabitlenir.

---

## Dosya Yapısı Özeti

| Dosya | Sorumluluk | Görev |
|---|---|---|
| `pyproject.toml`, `julia_env/Project.toml` | Pytest `julia` işareti, Julia `MixedModels` proje ortamı, `en_core_web_trf` kurulumu | Görev 1 |
| `src/posttrain_rt/lme_cv.py` | Modelleme çerçevesi, Wave 1 kalkanları, GECO blokları, CV bölmeleri, Python OLS arka ucu, *bootstrap*/permütasyon, Julia batch runner, Kapı 1 raporu | Görev 2–4 |
| `src/posttrain_rt/julia/fit_lme.jl` | Durumsuz Julia Arrow IPC batch LME/GLMM + *subject-conditional logLik* worker'ı | Görev 4 |
| `scripts/run_lme_cv.py` | `--suite primary\|sensitivity\|all`, CSV özetleri ve Kapı 1 çıktıları için CLI | Görev 5 |
| `src/posttrain_rt/colab_worker.py`, `colab_runner.py`, `modal_runner.py` | `[0.2..0.4]` / `[2.6..4.0]` için geriye-uyumlu opsiyonel `t_grid` & `run_modal_tail_scan` | Görev 6 |
| `src/posttrain_rt/temperature.py` | Nested-CV $T^*$, sınır algılama, `val_logits.npz` sürekli $T$ & çift-yönlü $T_{\text{eq}}$, `T_common`, H3 matrisi | Görev 7 |
| `scripts/run_temperature.py` | WP4.1–4.2 + opsiyonel `--run-tail-scan` için CLI | Görev 8 |
| `src/posttrain_rt/linguistics.py`, `scripts/prepare_linguistics.py` | `en_core_web_trf` `dep_len`, GECO parçalama/*shadow*, NS gold UD, stimulus düzeyi çeyrekler & entropi dilimleri | Görev 9 |
| `tests/test_{lme_cv,julia_integration,temperature,linguistics}.py` | Birim + sahte (mock) + gerçek `@pytest.mark.julia` doğrulama testleri | Görev 2–9 |

---

### Görev 1: Wave 2 Ortamı, Pytest İşaretleri ve `julia_env` Kurulumu

**Dosyalar:**
- Düzenle: `pyproject.toml:34-38`
- Oluştur: `julia_env/Project.toml`

**Arayüzler:**
- Üretir: Kurulu `julia` yürütülebilir dosyası (`julia >= 1.11`), örneklenmiş `julia_env/Project.toml` (`MixedModels`, `Arrow`, `DataFrames`, `JSON3`, `StatsModels`, `GLM`, `Distributions`), `<global_venv>` içinde kurulu `spacy-transformers` + `en_core_web_trf` ve `pyproject.toml` içinde `julia` pytest işareti.

- [x] **Adım 1: `pyproject.toml` içine `julia` işaretini ve varsayılan dışlamayı ekle**

`pyproject.toml:33-37` satırlarını varsayılan `pytest` çağrısı `slow`, `gpu` ve `julia` testlerini atlayacak biçimde güncelle (`addopts = "-m 'not slow and not gpu and not julia'"`) ve `markers` altına `"julia: Julia MixedModels.jl entegrasyon testi"` ekle.

- [x] **Adım 2: `julia_env/Project.toml` dosyasını oluştur**

Bağımlılıkları (`Arrow`, `DataFrames`, `Distributions`, `GLM`, `JSON3`, `MixedModels`, `StatsModels`) ve `[compat]` (`julia = "1.11"`) alanını içeren `julia_env/Project.toml` dosyasını yaz.

- [x] **Adım 3: Onaylı Wave 2 araçlarını kur (`spacy-transformers`, `en_core_web_trf`, Julia LTS ve `julia_env`)**

Çalıştır:
1. `<global_venv>/bin/pip install spacy-transformers` ve `<global_venv>/bin/python -m spacy download en_core_web_trf`
2. Makinede yoksa Julia 1.11+ LTS kur (`juliaup` veya resmî arşiv ile), ardından `julia_env` ortamını örnekle:
   `julia --project=julia_env -e 'using Pkg; Pkg.instantiate(); using MixedModels, Arrow, DataFrames, JSON3, StatsModels, GLM, Distributions; println("JULIA_ENV_OK")'`

- [x] **Adım 4: Ortamı ve mevcut testleri doğrula**

Çalıştır: `<global_venv>/bin/python -c "import spacy; nlp = spacy.load('en_core_web_trf'); print('TR_OK', [t.dep_ for t in nlp('The horse raced past the barn fell.')])"` ve `<global_venv>/bin/pytest`
Beklenen: `TR_OK ...`, `JULIA_ENV_OK` ve mevcut 84/84 testin tamamı geçer.

- [x] **Adım 5: Commit**

```bash
git add pyproject.toml julia_env/Project.toml
git commit -m "chore: configure julia_env, spacy en_core_web_trf, and pytest julia marker"
```

---

### Görev 2: Modelleme Çerçevesi, Wave 1 Denetim Kalkanı, GECO Bloklama ve CV Bölmeleri (`lme_cv.py` Bölüm 1)

**Dosyalar:**
- Oluştur: `src/posttrain_rt/lme_cv.py`
- Oluştur: `tests/test_lme_cv.py`

**Arayüzler:**
- Tüketir: `posttrain_rt.config` (`CorpusName`, `FamilyName`, `StageName`, `RtMetricName`, `temp_col_suffix`), Wave 1 şemaları (`{corpus}_rt`, `{corpus}_texts`, `{family}/{stage}/{corpus}.parquet`).
- Üretir: `ModelingConfig`, `FoldResult`, `ComparisonResult`, `assign_geco_blocks(texts_df: pd.DataFrame, block_size: int = 500, min_tail: int = 100) -> pd.DataFrame`, `prepare_modeling_frame(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, temp: float = 1.00) -> pd.DataFrame`, `build_cv_splits(frame_df: pd.DataFrame, cv_type: Literal["group", "subject"], n_splits: int = 10, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray, str]]`, `standardize_fold_columns(frame_df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, cols: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]`.

- [x] **Adım 1: Bloklama, Wave 1 kalkanları, spillover, CV bölmeleri ve sızıntısız ölçekleme için başarısız testleri yaz**

`tests/test_lme_cv.py` içinde şu testleri yaz:
- `test_assign_geco_blocks_merges_short_tail`: 1050 kelimelik sentetik GECO pasajı (`block_size=500, min_tail=100`) 2 blok (`0..499`, `500..1049`) üretir; 1150 kelimelik pasaj 3 blok (`0..499`, `500..999`, `1000..1149`) üretir ve `is_block_initial_2` her bloğun ilk 2 kelimesini işaretler.
- `test_prepare_modeling_frame_wave1_shields_and_spillover`: içinde `n_subtokens == 0` noktalama, `skipped=True` satırları, `has_non_alpha=True` komşular (`prev1_has_non_alpha`) ve MECO-EN `rt_go_past == 0.0` barındıran sentetik korpus üzerinde:
  - `prev1_surp`/`prev2_surp` değerlerinin skip filtresinden önce `n_subtokens == 0` satırlarını atladığını doğrular;
  - `prev1_skipped` sütununun göz takibi için doğru bağlandığını (SPR için `False` kaldığını) doğrular;
  - `exclude_prev_non_alpha=True` iken `has_non_alpha=True` sonrası 2 kelimenin düştüğünü, `False` iken kaldığını doğrular;
  - `rt_metric="go_past"` iken `rt_go_past <= 0` değerlerinin `NaN` olup dışlandığını, `target_type="skipped"` iken `skipped=True` satırlarının `y == 1` olarak tutulduğunu doğrular;
  - `passage_mean_surp` değerinin `group_id` bazında geçerli kelimeler (`n_subtokens > 0 & ~has_non_alpha`) üzerinden hesaplandığını doğrular.
- `test_build_cv_splits_and_leak_free_standardization`: `group` vs `subject` ayrıklığını, `n_groups <= n_splits` iken LOTO davranışını, `std == 0` sabit sütununun `1.0`'a düşmesini (`NaN` yok) ve `test` değerleri bozulduğunda `train` z-skorlarının değişmediğini doğrular (`İnceleme Odağı #1`).

- [x] **Adım 2: Testlerin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -v`
Beklenen: FAIL (`ModuleNotFoundError: No module named 'posttrain_rt.lme_cv'`).

- [x] **Adım 3: `src/posttrain_rt/lme_cv.py` içinde `ModelingConfig`, veri sınıfları, bloklama, `prepare_modeling_frame`, `build_cv_splits` ve `standardize_fold_columns` fonksiyonlarını yaz**

Tasarım §4.2 kurallarını bire bir uygula:
- `assign_geco_blocks`: `< min_tail` kuyruk kelimelerini önceki bloğa birleştirir, `pos_in_block` ve `is_block_initial_2` hesaplar.
- `prepare_modeling_frame`: `texts_df` + `inf_df`'yi `(text_id, word_id)` ile sıralar, yalnızca `n_subtokens > 0` satırları üzerinden stimulus-sıralı spillover hesaplar, `n_subtokens > 0 & ~has_non_alpha` üzerinden `group_id` bazlı `passage_mean_surp` üretir, filtreleme öncesi tam `rt_df` üzerinden `(subject_id, text_id, prev1_word_id)` ile `prev1_skipped` bağlar, `target_type` (`"rt"` vs `"skipped"`), MECO `rt_go_past <= 0` → `NaN`, RT sınırları (`3000.0` vs `10000.0`), `exclude_prev_non_alpha`, `exclude_window_boundary` kurallarını uygular ve kararlı `row_uid: int64` atar.
- `build_cv_splits`: `np.random.default_rng(seed)` ile grup etiketlerini deterministik karıştırıp `GroupKFold(n_splits=min(n_splits, n_groups))` döndürür.
- `standardize_fold_columns`: `mean` ve `ddof=0` `std` (`0.0` veya sonlu olmayan durumda `1.0`) değerlerini yalnızca `train_idx` üzerinde hesaplayıp uygular.

- [x] **Adım 4: Testleri, linter'ı ve tip kontrolünü çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -v`, `<global_venv>/bin/ruff check src/posttrain_rt/lme_cv.py tests/test_lme_cv.py` ve `<global_venv>/bin/mypy`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/lme_cv.py tests/test_lme_cv.py
git commit -m "feat(lme_cv): add ModelingConfig, GECO blocking, Wave 1 shields, spillover, and CV splits"
```

---

### Görev 3: Saf Python Panel OLS Arka Ucu, Küme Bootstrap/Permütasyon ve Yol Temizleyici (`lme_cv.py` Bölüm 2)

**Dosyalar:**
- Düzenle: `src/posttrain_rt/lme_cv.py`
- Düzenle: `tests/test_lme_cv.py`

**Arayüzler:**
- Tüketir: `standardize_fold_columns` (Görev 2).
- Üretir: `fit_panel_within_ols(frame_df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, formula_cols: Sequence[str], cv_type: Literal["group", "subject"]) -> tuple[np.ndarray, dict[str, float]]`, `cluster_bootstrap_delta(diffs: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]`, `cluster_permutation_pvalue(diffs: np.ndarray, clusters: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float`, `sanitize_error_text(text: str, project_root: Path | None = None) -> str`.

- [x] **Adım 1: Panel OLS logLik, bootstrap/permütasyon ve yol temizleme için başarısız testleri yaz**

`tests/test_lme_cv.py` içine ekle:
- `test_fit_panel_within_ols_recovers_surprisal_signal`: gerçek `y`'nin `surp` ile arttığı sentetik çapraz rastgele etkili veri setinde (`subject_id` + `group_id`) `M1` (`surp`) modelinin test `sum_loglik` açısından `M0`'ı geçtiğini, `stats` sözlüğünün tam olarak `{"mean_loglik", "sum_loglik", "sigma_resid", "sigma_unseen", "n_train", "n_test"}` anahtarlarını döndürdüğünü ve `std == 0` / test-pertürbasyon değişmezliğini (`İnceleme Odağı #1`) doğrular.
- `test_cluster_bootstrap_and_permutation`: deterministik güven aralıklarını (`boot_ci_low < mean < boot_ci_high`), güçlü pozitif küme sinyalinde `p_perm < 0.01`, simetrik sıfır-ortalamalı kümelerde `p_perm > 0.2` ve tek-küme sınır durumunu doğrular.
- `test_sanitize_error_text_strips_home_paths`: `/home/alice/code/...` ve `C:\Users\bob\...` metinlerinin `<path>` / göreli depo yollarına temizlendiğini doğrular.

- [x] **Adım 2: Testlerin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -k "panel or cluster or sanitize" -v`
Beklenen: FAIL (`ImportError`).

- [x] **Adım 3: `fit_panel_within_ols`, `cluster_bootstrap_delta`, `cluster_permutation_pvalue` ve `sanitize_error_text` fonksiyonlarını `src/posttrain_rt/lme_cv.py` içinde uygula**

- `fit_panel_within_ols`: `formula_cols`'u `standardize_fold_columns` ile yalnızca `train_idx` üzerinde z-skorla; görülen küme (`"group"` CV için `subject_id`, `"subject"` CV için `group_id`) ortalamalarından arındırıp OLS `beta` değerini `np.linalg.lstsq` ile çöz; görülen küme küçültme (shrinkage) BLUP'larını $\hat{u}$ hesapla ve toplam artık varyansını yöntem-of-moments ile $\hat{\sigma}_{\text{resid}}^2$ ve $\hat{\sigma}_{\text{unseen}}^2$ (`>= 0.0`) olarak ayrıştır; `test_idx` için Gaussian $\ell_i$ üret.
- `cluster_bootstrap_delta` & `cluster_permutation_pvalue`: `diffs` vektörünü benzersiz kümelere göre topla; `B=2000` küme yeniden örnekleme (küme gözlem sayısı ağırlıklı) ve `B=5000` eşleştirilmiş Rademacher $\pm 1$ işaret-çevirme (`seed=42`) çalıştır.

- [x] **Adım 4: Testleri, linter'ı ve tip kontrolünü çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -v`, `<global_venv>/bin/ruff check src/posttrain_rt/lme_cv.py tests/test_lme_cv.py` ve `<global_venv>/bin/mypy`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/lme_cv.py tests/test_lme_cv.py
git commit -m "feat(lme_cv): add pure-Python panel OLS backend, cluster inference, and path sanitizer"
```

---

### Görev 4: Durumsuz Julia Batch Worker ve Python Runner (`fit_lme.jl`, `lme_cv.py` Bölüm 3, `test_julia_integration.py`)

**Dosyalar:**
- Oluştur: `src/posttrain_rt/julia/fit_lme.jl`
- Düzenle: `src/posttrain_rt/lme_cv.py`
- Düzenle: `tests/test_lme_cv.py`
- Oluştur: `tests/test_julia_integration.py`

**Arayüzler:**
- Tüketir: `ModelingConfig`, `FoldResult`, `ComparisonResult`, `cluster_bootstrap_delta`, `cluster_permutation_pvalue`, `sanitize_error_text` (Görev 2–3); `sha256_file` (`posttrain_rt.colab_runner`).
- Üretir: `fit_lme.jl` CLI (`--data <frame.arrow> --jobs <jobs.json> --out-dir <out_dir>`), `build_model_jobs(frame_df: pd.DataFrame, splits: Sequence[tuple[np.ndarray, np.ndarray, str]], model_specs: Sequence[dict[str, object]], cv_type: Literal["group", "subject"]) -> tuple[pd.DataFrame, list[dict[str, object]]]`, `run_julia_batch(frame_df: pd.DataFrame, jobs: Sequence[dict[str, object]], work_dir: Path, julia_bin: str = "julia", force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]`, `aggregate_comparison(family: FamilyName, stage: StageName, corpus: CorpusName, modality: Literal["eye_tracking", "spr"], cv_type: Literal["group", "subject"], variant: str, contrast_name: str, frame_df: pd.DataFrame, results_df: pd.DataFrame, obs_ll_df: pd.DataFrame, alt_job_prefix: str, base_job_prefix: str, base_stage_diffs: np.ndarray | None = None) -> tuple[ComparisonResult, np.ndarray]`, `build_gate1_diagnostics(primary_df: pd.DataFrame, sensitivity_df: pd.DataFrame | None, out_path: Path) -> Path`.

- [x] **Adım 1: Sahte (mock) Julia birim testlerini ve `@pytest.mark.julia` entegrasyon testlerini yaz**

- `tests/test_lme_cv.py` içinde:
  - `test_run_julia_batch_resume_and_partial_failure`: `subprocess.run` çağrısını mock'layarak 1 katmanın `converged=False, error_msg="/home/user/err"` ve 1 katmanın `is_singular=True` döndüğü `job_results.json` + `obs_loglik.arrow` üret; geçerli `run.manifest.json` SHA-256 önbelleğinin yeniden koşuyu atladığını, bozuk manifestte yeniden çalıştığını, `error_msg` içindeki mutlak yolların temizlendiğini ve `aggregate_comparison` içinde yalnızca başarısız katmanın dışlanıp `n_failed_folds=1`, `n_singular_folds=1` raporlandığını doğrula (`İnceleme Odağı #3`).
  - `test_build_gate1_diagnostics_sections`: 5 zorunlu başlığın (`Birincil`, `Yakınsama`, `CV`, `raw` vs `minimal_chat`, `Kapı 1`) varlığını ve `/home/` yolu olmadığını doğrula.
- `tests/test_julia_integration.py` (`@pytest.mark.julia`) içinde:
  - `test_julia_gaussian_lme_matches_python_panel`: sentetik çapraz rastgele etkili çerçeve (`N=1200`) üzerinde gerçek `run_julia_batch` ile `M0`, `M1`, `M1_quad`, `M1_rs` koş ve katman logLik'lerini `fit_panel_within_ols` ile karşılaştır (`r > 0.99` ve aynı `M1 > M0` kazananı).
  - `test_julia_binomial_glmm_and_partial_failure`: `M0_skip` / `M1_skip` (`family="binomial"`) ile aynı batch içine bilerek hatalı bir iş ekle; geçerli işlerin başarılı olup (`obs_loglik.arrow` test satır sayısını tutar) hatalı işin çökmeden `converged=false` döndüğünü doğrula (`İnceleme Odağı #3`).

- [x] **Adım 2: Birim testlerinin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -k "julia_batch or gate1" -v`
Beklenen: FAIL (`ImportError`).

- [x] **Adım 3: `src/posttrain_rt/julia/fit_lme.jl` ve `src/posttrain_rt/lme_cv.py` içindeki Julia runner/toplayıcı fonksiyonlarını uygula**

`fit_lme.jl` için temel kurallar:
- `frame.arrow` (`Arrow.Table` → `DataFrame`) ve `jobs.json` dosyalarını tek seferde oku.
- Her iş için `train = df[df[fold_col] .!= test_fold, :]` ve `test = df[df[fold_col] .== test_fold, :]` dilimlerini al; `standardize_cols` için `mean`/`std` (`std == 0` ise `1.0`) yalnız `train` üzerinde hesaplayıp katmana özel `z_*` ve `z_*_sq` sütunlarını oluştur; `MixedModel` (ML, `REML=false`, `BOBYQA`, `maxfeval=10000`) veya `GeneralizedLinearMixedModel(..., Bernoulli(), LogitLink(); fast=true)` uydur; `ranef(m)` ile BLUP'ları çekip *subject-conditional Gaussian logLik* (`"group"` CV'de $+\hat{\sigma}_{\text{group}}^2$, `"subject"` CV'de $+\hat{\sigma}_{\text{subject}}^2$) ya da `[1e-12, 1-1e-12]` kırpılmış Bernoulli logLik hesapla; her işi `try ... catch` ile sararak çökme olmadan `converged=false` + temizlenmiş `error_msg` yaz; `job_results.json` ve `obs_loglik.arrow` çıktılarını atomik yaz.
- `lme_cv.py` içinde `julia_env` yolunu `Path(__file__).resolve().parents[2] / "julia_env"` ile çöz, `shutil.which(julia_bin)` yoksa kurulum ipucuyla hemen hata ver, SHA-256 `run.manifest.json` atomik devamlılığını yönet ve `aggregate_comparison` + `build_gate1_diagnostics` fonksiyonlarını yaz.

- [x] **Adım 4: Hem birim testlerini hem `@pytest.mark.julia` entegrasyon testlerini çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -v`, `<global_venv>/bin/pytest -m julia tests/test_julia_integration.py -v`, `<global_venv>/bin/ruff check .` ve `<global_venv>/bin/mypy`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/julia/fit_lme.jl src/posttrain_rt/lme_cv.py tests/test_lme_cv.py tests/test_julia_integration.py
git commit -m "feat(lme_cv): add stateless Julia MixedModels.jl Arrow batch worker and runner"
```

---

### Görev 5: WP3.1–WP3.2 LME/CV CLI Orkestratörü (`scripts/run_lme_cv.py`)

**Dosyalar:**
- Oluştur: `scripts/run_lme_cv.py`
- Düzenle: `tests/test_lme_cv.py`

**Arayüzler:**
- Tüketir: `lme_cv` (`ModelingConfig`, `prepare_modeling_frame`, `build_cv_splits`, `build_model_jobs`, `run_julia_batch`, `aggregate_comparison`, `build_gate1_diagnostics`), `config` (`CHECKPOINTS`, `OPEN_CORPORA`, `iter_checkpoints`).
- Üretir: `scripts/run_lme_cv.py` (`main(argv: Sequence[str] | None = None) -> int`), çıktılar: `outputs/lme_cv/summary_primary.csv`, `outputs/lme_cv/summary_sensitivity.csv`, `outputs/lme_cv/gate1_diagnostics.md`.

- [x] **Adım 1: `scripts/run_lme_cv.py` için başarısız CLI testini yaz**

`tests/test_lme_cv.py` içine `test_run_lme_cv_cli_primary_and_missing_minimal_chat` ekle:
- Sentetik işlenmiş/çıkarım dizinleri ve mock `run_julia_batch` ile `scripts/run_lme_cv.py --suite primary --corpora provo --family olmo2_7b` çağrısının `summary_primary.csv` ve `gate1_diagnostics.md` dosyalarını tam `ComparisonResult` sütunlarıyla (`base` dışı aşamalarda `delta_vs_base` dolu) ürettiğini doğrular.
- `--skip-minimal-chat` verilmeden `minimal_chat` pilot dosyaları eksikse `--suite sensitivity` komutunun hemen hata verdiğini, verildiğinde ise `M1_quad-M0` + `M1_quad-M1` kontrastlarını ve göz takibi kapılamasını (`natural_stories` üzerinde `go_past`/`total`/`skipped_glmm` atlanır) doğru yürüttüğünü doğrular.

- [x] **Adım 2: Testin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -k "cli" -v`
Beklenen: FAIL (`ModuleNotFoundError` / `FileNotFoundError`).

- [x] **Adım 3: `scripts/run_lme_cv.py` dosyasını uygula**

`[--corpora ...] [--family ...] [--stage ...] [--suite primary|sensitivity|all] [--skip-minimal-chat] [--julia-bin julia] [--processed-dir data/processed] [--inference-dir outputs/inference] [--pilot-dir outputs/pilot/runs/minimal_chat/inference] [--out-dir outputs/lme_cv] [--force]` seçeneklerini destekle; Tasarım §4.3'teki 9 varyantlı sensitivity matrisini çalıştırıp CSV ve `gate1_diagnostics.md` dosyalarını atomik yaz.

- [x] **Adım 4: Testleri, ruff ve mypy'ı (`scripts` dahil) çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_lme_cv.py -v`, `<global_venv>/bin/ruff check . scripts`, `<global_venv>/bin/mypy` ve `<global_venv>/bin/mypy scripts`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add scripts/run_lme_cv.py tests/test_lme_cv.py
git commit -m "feat(scripts): add WP3.1-3.2 run_lme_cv CLI for primary, sensitivity, and Gate 1 outputs"
```

---

### Görev 6: Hedefli Modal Kuyruk Taraması Uzantısı (`colab_worker.py`, `colab_runner.py`, `modal_runner.py`)

**Dosyalar:**
- Düzenle: `src/posttrain_rt/colab_worker.py:148-198,280-320`
- Düzenle: `src/posttrain_rt/colab_runner.py:74-103`
- Düzenle: `src/posttrain_rt/modal_runner.py:51-133,192-275`
- Düzenle: `tests/test_colab_runner.py`

**Arayüzler:**
- Tüketir: `inference.score_corpus`, `config.T_GRID`, `colab_runner.is_valid_manifest_output`, `modal_runner._run_modal_plan`.
- Üretir: `colab_worker.run_worker` & `_score_and_write_corpus` üzerinde opsiyonel `t_grid: Sequence[float] = T_GRID`, `colab_runner.is_valid_manifest_output` üzerinde opsiyonel `expected_t_grid: Sequence[float] | None = None` ve `modal_runner.run_modal_tail_scan(targets: Sequence[tuple[CheckpointSpec, CorpusName, Literal["low", "high"], tuple[float, ...]]], processed_root: Path, outputs_root: Path, gpu: ModalGpu = "auto", force: bool = False) -> list[Path]`.

- [x] **Adım 1: Özel `t_grid` manifest doğrulaması ve kuyruk taraması yol yönlendirmesi için başarısız testleri yaz**

Eklenecek testler:
- `is_valid_manifest_output(..., expected_t_grid=(2.6, 2.7))` çağrısı manifestteki `t_grid` eşleştiğinde `True`, uyuşmadığında `False` döner; `expected_t_grid` verilmediğinde Wave 1 davranışı bire bir korunur.
- Mock'lanmış `run_modal_tail_scan` çağrısı `side="low"` ve `side="high"` için ayrı uzak dizinler planlar, `outputs/inference/` altına asla dokunmaz ve çıktıları yalnızca `outputs_root / "temperature" / "tail_scans" / spec.family / spec.stage / f"{corpus}_{side}.parquet"` yoluna indirir (`İnceleme Odağı #4`).

- [x] **Adım 2: Testlerin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_colab_runner.py -v`
Beklenen: FAIL (`TypeError` / eksik `run_modal_tail_scan`).

- [x] **Adım 3: Geriye uyumlu `t_grid` ve `run_modal_tail_scan` desteğini uygula**

- `colab_worker.py`: `_score_and_write_corpus` ve `run_worker` içine `t_grid: Sequence[float] = T_GRID` ekle ve manifeste `list(t_grid)` yaz.
- `colab_runner.py`: `is_valid_manifest_output` içine keyword-only `expected_t_grid: Sequence[float] | None = None` ekleyip yuvarlanmış float listelerini (`round(float(x), 6)`) karşılaştır.
- `modal_runner.py`: `_ModalPlannedStep` / `_execute_checkpoint_steps_on_volume` üzerinden opsiyonel `t_grid` geçir ve `run_modal_tail_scan` içinde `run_id = f"tail_{uuid.uuid4().hex[:12]}"`, uzak dizin `f"{run_id}/tail_scans/{spec.family}/{spec.stage}/{side}"` ve yerel hedef `outputs_root / "temperature" / "tail_scans" / spec.family / spec.stage / f"{corpus}_{side}.parquet"` kullanarak çalıştır.

- [x] **Adım 4: Testleri, ruff ve mypy'ı çalıştır**

Çalıştır: `<global_venv>/bin/pytest`, `<global_venv>/bin/ruff check . scripts` ve `<global_venv>/bin/mypy`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/colab_worker.py src/posttrain_rt/colab_runner.py src/posttrain_rt/modal_runner.py tests/test_colab_runner.py
git commit -m "feat(modal): add backward-compatible t_grid and targeted run_modal_tail_scan"
```

---

### Görev 7: Nested-CV $T^*$, Sürekli `val_logits.npz` Kalibrasyonu, Çift-Yönlü $T_{\text{eq}}$ ve Ortak PPL Tabanı (`temperature.py`)

**Dosyalar:**
- Oluştur: `src/posttrain_rt/temperature.py`
- Oluştur: `tests/test_temperature.py`

**Arayüzler:**
- Tüketir: `lme_cv` (`ModelingConfig`, `ComparisonResult`, `prepare_modeling_frame`, `build_cv_splits`, `build_model_jobs`, `fit_panel_within_ols`, `run_julia_batch`, `aggregate_comparison`), `config` (`T_GRID`, `FamilyName`, `StageName`, `CorpusName`, `temp_col_suffix`).
- Üretir: `detect_boundary_hits(tstar_by_fold: Sequence[float], candidate_temps: Sequence[float]) -> Literal["none", "low", "high"]`, `merge_tail_scan_columns(inf_df: pd.DataFrame, tail_paths: Sequence[Path]) -> tuple[pd.DataFrame, tuple[float, ...]]`, `select_nested_tstar(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, candidate_temps: Sequence[float] = T_GRID, n_inner_splits: int = 5) -> tuple[pd.DataFrame, Literal["none", "low", "high"]]`, `evaluate_nested_tstar_outer(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, tstar_by_fold: Mapping[int, float], family: FamilyName, stage: StageName, corpus: CorpusName, work_dir: Path, julia_bin: str = "julia", force: bool = False) -> ComparisonResult`, `fit_continuous_val_temperature(val_npz_path: Path) -> dict[str, float]`, `solve_bidirectional_teq(base_val_npz: Path, target_val_npz: Path) -> dict[str, float]`, `solve_common_reachable_ppl(val_npz_by_stage: Mapping[StageName, Path]) -> dict[str, object]`, `evaluate_equal_ppl_suite(family: FamilyName, corpus: CorpusName, teq_rows: pd.DataFrame, processed_root: Path, outputs_root: Path, work_dir: Path, julia_bin: str = "julia", force: bool = False) -> pd.DataFrame`, `build_h3_matrix_report(nested_df: pd.DataFrame, teq_df: pd.DataFrame, out_path: Path) -> Path`.

- [x] **Adım 1: Nested-CV $T^*$, sınır tespiti, kuyruk birleştirme, sürekli $T$, çift-yönlü $T_{\text{eq}}$, teğetsel `T_common` ve H3 matrisi için başarısız testleri yaz**

`tests/test_temperature.py` içinde:
- `test_detect_boundary_hits_even_fold_tie_and_merge_tail_scans`: `5/10` katmanın `2.50` seçmesinde `"high"` tetiklendiğini (`İnceleme Odağı #4`), `1e-9` beraberlik toleransında `1.00`'a en yakın `T`'nin seçildiğini ve `merge_tail_scan_columns` fonksiyonunun Wave 1 + `_low` + `_high` Parquet sütunlarını çakışmasız birleştirdiğini doğrular.
- `test_select_nested_tstar_leak_free`: gerçek RT'nin `T=1.50` surprisal'ıyla hizalı olduğu sentetik veride iç CV'nin test satırlarını görmeden her dış katmanda `1.50` seçtiğini ve `evaluate_nested_tstar_outer` (mock Julia) ile her katmanın seçili `surprisal_{suf}` sütununu bağlayıp `Recovery` (`base <= stage` iken `NaN`) hesapladığını doğrular.
- `test_val_logits_continuous_bidirectional_teq_and_common_tangential_min`: Base'in `T=1.00`'da (`~4.0`), darboğaz aşama `rlvr`'nin `T=1.20`'de (`~8.0`) minimum PPL aldığı sentetik `val_logits.npz` üzerinde:
  - `fit_continuous_val_temperature` fonksiyonunun `T*_NLL` (`1.00` ve `1.20`) bulduğunu;
  - `solve_bidirectional_teq` fonksiyonunun `rlvr(1.0)` PPL'sini `1e-4` içinde tutturan hem `teq_low < 1.0` hem `teq_high > 1.0` köklerini döndürdüğünü ve hedef PPL `[0.25, 4.0]` dışına çıkarsa `out_of_bounds=True` işaretlediğini;
  - `solve_common_reachable_ppl` fonksiyonunun darboğaz `rlvr` aşamasında `brentq` işaret-değişimi çökmesi olmadan (`İnceleme Odağı #2`) `t_common_low == t_common_high == t_nll_cont` atadığını ve `base` için iki kök çözdüğünü doğrular.
- `test_build_h3_matrix_report_classifications`: otomatik tanı etiketlerinin (`H1+H3 tam geri kazanım`, `kısmi geri kazanım`, `yapısal kayma`, `bozulma yok`) %95 GA ve `p_perm` değerleriyle birlikte yazıldığını doğrular.

- [x] **Adım 2: Testlerin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_temperature.py -v`
Beklenen: FAIL (`ModuleNotFoundError`).

- [x] **Adım 3: `src/posttrain_rt/temperature.py` modülünü uygula**

Tasarım §4.4 kurallarını bire bir uygula:
- `candidate_temps` üzerinde `fit_panel_within_ols` çağıran 5-fold iç `GroupKFold` döngüsü; `run_julia_batch` öncesi her `fold_id` için seçilen `T_k*` surprisal sütunlarını bağlayan dış $T^*$ değerlendirmesi;
- `float32 log_softmax(logits / T)` (bit cinsinden, $\log_2$) üzerinde `minimize_scalar(..., bounds=(0.25, 4.0), method="bounded")` ve `brentq` kök bulma + darboğaz aşamanın teğetsel minimumu için açık koruma;
- En yakın ızgara eşlemesi + `interp_max_diff_bits` lineer iki-komşu farkı kontrolü;
- `evaluate_equal_ppl_suite`: hem `pairwise_teq` hem `common_ppl` kollarını (`M1` ve `group_id` bazlı `M1_pmean` ile) Julia `run_julia_batch` üzerinden çalıştırır;
- `build_h3_matrix_report`: çift-kör temiz `h3_matrix_report.md` üretir.

- [x] **Adım 4: Testleri, ruff ve mypy'ı çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_temperature.py -v`, `<global_venv>/bin/ruff check src/posttrain_rt/temperature.py tests/test_temperature.py` ve `<global_venv>/bin/mypy`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/temperature.py tests/test_temperature.py
git commit -m "feat(temperature): add leak-free nested-CV T*, bidirectional T_eq, and H3 report"
```

---

### Görev 8: WP4.1–WP4.2 Sıcaklık CLI Orkestratörü (`scripts/run_temperature.py`)

**Dosyalar:**
- Oluştur: `scripts/run_temperature.py`
- Düzenle: `tests/test_temperature.py`

**Arayüzler:**
- Tüketir: `temperature`, `modal_runner.run_modal_tail_scan`, `config`.
- Üretir: `scripts/run_temperature.py` (`main(argv: Sequence[str] | None = None) -> int`), çıktılar: `outputs/temperature/{nested_tstar_results,val_logits_calibration,teq_equal_ppl_results}.csv` ve `h3_matrix_report.md`.

- [x] **Adım 1: `scripts/run_temperature.py` için başarısız CLI testini yaz**

`tests/test_temperature.py` içine `test_run_temperature_cli_boundary_without_and_with_tail_scan` ekle:
- `boundary_hit != "none"` durumunda `--run-tail-scan` verilmezse CLI'nin çökmeden `needs_tail_scan=True` ve `used_tail_scan=False` ile tamamlandığını doğrular.
- `--run-tail-scan` verildiğinde (mock `run_modal_tail_scan`), yalnızca `boundary_hit` hedefleri (sınır dışı `T_eq` kökleri dahil) için kuyruk taraması çağırdığını, kuyruk sütunlarını birleştirdiğini ve `used_tail_scan=True` yazdığını doğrular.

- [x] **Adım 2: Testin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_temperature.py -k "cli" -v`
Beklenen: FAIL.

- [x] **Adım 3: `scripts/run_temperature.py` dosyasını uygula**

`[--corpora ...] [--family ...] [--run-tail-scan] [--gpu auto|L4|A100] [--julia-bin julia] [--processed-dir data/processed] [--outputs-dir outputs] [--force]` bayraklarını destekle; kalibrasyon → nested-CV $T^*$ → opsiyonel kuyruk taraması & yeniden koşu → eşit-PPL paketi → H3 matris raporu akışını bağla.

- [x] **Adım 4: Testleri, ruff ve mypy'ı çalıştır**

Çalıştır: `<global_venv>/bin/pytest tests/test_temperature.py -v`, `<global_venv>/bin/ruff check . scripts` ve `<global_venv>/bin/mypy scripts`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add scripts/run_temperature.py tests/test_temperature.py
git commit -m "feat(scripts): add WP4.1-4.2 run_temperature CLI with optional Modal tail scan"
```

---

### Görev 9: Dilbilimsel Ön Etiketleme ve Sözdizimsel Zorluk Alt Kümeleri (`linguistics.py`, `prepare_linguistics.py`)

**Dosyalar:**
- Oluştur: `src/posttrain_rt/linguistics.py`
- Oluştur: `scripts/prepare_linguistics.py`
- Oluştur: `tests/test_linguistics.py`

**Arayüzler:**
- Tüketir: `corpora._download_file_atomic`, `config` (`CorpusName`, `OPEN_CORPORA`), `{corpus}_{texts,passages,rt}.parquet`, Base `{olmo2_7b,olmo3_7b}/base/{corpus}.parquet`.
- Üretir: `download_natural_stories_gold(raw_dir: Path, force: bool = False) -> Path`, `annotate_corpus_linguistics(corpus: CorpusName, texts_df: pd.DataFrame, passages_df: pd.DataFrame, rt_df: pd.DataFrame, base_olmo2_inf: pd.DataFrame, base_olmo3_inf: pd.DataFrame, nlp: Any, gold_ns_dir: Path | None = None) -> pd.DataFrame`, `build_linguistics_summary(ling_dfs: Mapping[CorpusName, pd.DataFrame], out_path: Path) -> pd.DataFrame` ve `scripts/prepare_linguistics.py`.

- [x] **Adım 1: Stimulus-düzeyi çeyrekler, `"Int8"` Parquet gidiş-dönüşü, GECO *shadow*/parçalama, çoklu-token `spaCy` baş seçimi ve NS gold UD hizalaması için başarısız testleri yaz**

`tests/test_linguistics.py` içinde:
- `test_stimulus_quantiles_and_nullable_int8_roundtrip`: `freq_quartile`, `entropy_bin_*` ve `p75` eşiğinin yalnızca geçerli benzersiz kelimeler (`texts_df` içinde `n_subtokens > 0 & ~has_non_alpha`) üzerinden hesaplandığını, `rt_df` atlama sayılarından etkilenmediğini, `has_non_alpha=True` satırlarını `<NA>`/`NaN` maskelediğini ve Parquet yaz-oku sonrasında `"Int8"` tipinin korunduğunu doğrular (`İnceleme Odağı #5`).
- `test_geco_ellipsis_shadow_chunking_and_multitoken_span_head`: `again...after` (`has_non_alpha=True`) ve ekli/tireli çoklu-token kelime (`don't`) içeren sentetik GECO pasajı üzerinde sahte `spaCy` `nlp` hattı ile: *shadow* boşluklamanın komşu geçerli hizalamaları koruduğunu, `again...after` için `spacy_align_ok=False` ve `spacy_dep_len=NaN` atandığını, çoklu-token aralıkta başı `[core_start, core_end)` dışına bakan tokenın seçildiğini ve parçalamanın monoton `spacy_sent_id` koruduğunu doğrular (`İnceleme Odağı #5`).
- `test_natural_stories_gold_ud_alignment`: `natural_stories` kelimelerine hizalanan sentetik `.conllu` + *construction* TSV ile `gold_dep_len`, `gold_deprel`, `is_garden_path`, `construction_type` sütunlarının dolduğunu ve `build_linguistics_summary` korelasyon hesabını doğrular.

- [x] **Adım 2: Testlerin başarısız olduğunu doğrula**

Çalıştır: `<global_venv>/bin/pytest tests/test_linguistics.py -v`
Beklenen: FAIL (`ModuleNotFoundError`).

- [x] **Adım 3: `src/posttrain_rt/linguistics.py` ve `scripts/prepare_linguistics.py` dosyalarını uygula**

- `languageMIT/naturalstories` gold UD ve *construction* dosyalarını inceleyip `data/raw/natural_stories/gold_ud/` altına atomik olarak indir.
- GECO için `~2.000` kelimelik cümle-sonu güvenli parçalama ve `...` *parse shadow* ofset haritalamasını kur.
- `annotate_corpus_linguistics`, `build_linguistics_summary` ve deterministik CUDA → CPU geri dönüşlü + SHA-256 manifestli `scripts/prepare_linguistics.py [--corpora ...] [--spacy-model en_core_web_trf] [--device auto|cuda|cpu] [--force]` komutunu uygula.

- [x] **Adım 4: Testleri, ruff ve mypy'ı çalıştır**

Çalıştır: `<global_venv>/bin/pytest`, `<global_venv>/bin/ruff check . scripts`, `<global_venv>/bin/mypy` ve `<global_venv>/bin/mypy scripts`
Beklenen: PASS.

- [x] **Adım 5: Commit**

```bash
git add src/posttrain_rt/linguistics.py scripts/prepare_linguistics.py tests/test_linguistics.py
git commit -m "feat(linguistics): add WP3.3/WP4.3 spaCy trf annotation and Natural Stories gold UD alignment"
```

---

### Görev 10: Tam Wave 2 Çalıştırması, Kapı 1 + H3 Doğrulaması, WP4.4 CMCL 2027 Kontrolü ve Son Hijyen Denetimi

**Dosyalar:**
- Düzenle: `docs/research-plan.md` (WP4.4 CMCL 2027 OpenReview tarih/format güncellemesi + Hafta 3–4 durum/onay kutuları)

**Arayüzler:**
- Tüketir: Tüm Wave 2 CLI scriptleri (`scripts/prepare_linguistics.py`, `scripts/run_lme_cv.py`, `scripts/run_temperature.py`) ve Wave 1 dondurulmuş çıktıları.
- Üretir: `data/processed/{corpus}_linguistics.parquet`, `outputs/diagnostics/linguistics_summary.csv`, `outputs/lme_cv/{summary_primary,summary_sensitivity}.csv`, `outputs/lme_cv/gate1_diagnostics.md`, `outputs/temperature/{nested_tstar_results,val_logits_calibration,teq_equal_ppl_results}.csv`, `outputs/temperature/h3_matrix_report.md` ve güncellenmiş `docs/research-plan.md`.

- [x] **Adım 1: `scripts/prepare_linguistics.py` komutunu çalıştır**

Çalıştır: `<global_venv>/bin/python scripts/prepare_linguistics.py`
Doğrula: 4 `{corpus}_linguistics.parquet` dosyası üretildi ve `outputs/diagnostics/linguistics_summary.csv` dosyasında `align_ok_rate` ile `natural_stories` gold korelasyonu ($r \ge 0.70$) temiz.

- [x] **Adım 2: `scripts/run_lme_cv.py --suite all` komutunu çalıştır**

Çalıştır: `<global_venv>/bin/python scripts/run_lme_cv.py --suite all`
Doğrula: `outputs/lme_cv/summary_primary.csv` (32 satır: 8 checkpoint × 4 korpus), `outputs/lme_cv/summary_sensitivity.csv` ve `outputs/lme_cv/gate1_diagnostics.md` üretildi; birincilde `n_failed_folds == 0` ve Kapı 1 eğri kararlılığını incele.

- [ ] **Adım 3: `scripts/run_temperature.py` (ve `needs_tail_scan == True` varsa `--run-tail-scan`) çalıştır**

Çalıştır: `<global_venv>/bin/python scripts/run_temperature.py`
`outputs/temperature/nested_tstar_results.csv` ve `val_logits_calibration.csv` dosyalarını kontrol et; `needs_tail_scan == True` olan hedef varsa Modal üzerinde `<global_venv>/bin/python scripts/run_temperature.py --run-tail-scan` çalıştır.
Doğrula: `outputs/temperature/teq_equal_ppl_results.csv` ve `outputs/temperature/h3_matrix_report.md` eksiksiz üretildi.

Not: H3 birincil ölçütü artık $\Delta_{\text{matched}}$ (F kararı, 11 Ara; bkz. research-plan §3); eşleştirilmiş test mevcut (`53a2d22`, `324457e`).

- [x] **Adım 4: WP4.4 CMCL 2027 kontrolü yap ve `docs/research-plan.md` dosyasını güncelle**

CMCL 2027 OpenReview / COLING 2027 çalıştay takvimini ve formatını doğrula; `docs/research-plan.md` Bölüm 4, 6.2 ve 7.1–7.2'yi (12 Ara öncesi numaralama; arşivlenmiş sürümde) güncelleyip tamamlanan Wave 2 maddelerini işaretle.

- [ ] **Adım 5: Tüm kalite ve çift kör hijyen kapılarını çalıştır ve doküman güncellemesini commit et**

Çalıştır:
- `<global_venv>/bin/pytest`
- `<global_venv>/bin/pytest -m julia`
- `<global_venv>/bin/ruff check . scripts`
- `<global_venv>/bin/mypy`
- `<global_venv>/bin/mypy scripts`
- `outputs/lme_cv/*.{csv,md}`, `outputs/temperature/*.{csv,md}`, `outputs/diagnostics/linguistics_summary.csv` ve `docs/research-plan.md` üzerinde çift kör hijyen taraması yap (sıfır kişisel kullanıcı adı veya ev dizini yolu).

```bash
git add docs/research-plan.md
git commit -m "docs: record Wave 2 completion and WP4.4 CMCL 2027 schedule update"
```

---

## Wave 2 Genişletmesi (10 Ara 2026 kararları): Replikasyon Kilitleri, Doğrulayıcı Test, Önceden Belirlenmiş Replikasyon ve Kapanış (Görev 11–19)

**Amaç:** 10 Aralık 2026 F kararlarını uygulamak, test etmek ve çalıştırmak. Kararların gerekçesi: `docs/research-plan.md` arşivlenmiş sürümün §1.1, §1.3, §1.4, §4.3'ü (güncel: §3, §4); `docs/notes/project-status.md` §8. Gemini değerlendirmesi sonrası güncellendi.
- **Hipotez kilitleri:** iki aşamalı.
- **Doğrulayıcı test:** yalnız görülmemiş hücrelerde.
- **Replikasyon:** Tülu 3 8B (Llama-3.1) ve OneStop.
- **Keşifsel ekler:** mevcut veriyle.
- **Wave 2 kapanışı.**

**Mimari:**
- Yeni hesaplar Wave 2'nin kalıcı ara çıktılarını kullanır, yeni LME fit'i gerektirmez:
  - `outputs/lme_cv/runs/*/obs_loglik.arrow` (satır başına `row_uid`, `job_id`, `loglik`) ve `frame.arrow`;
  - `outputs/inference/`.
- Replikasyon mevcut boru hattını yeniden kullanır, ama ayrı bir çıktı kökü kullanır: `outputs/replication/{inference,validation_logits,lme_cv,contrasts,temperature}`. Wave 1/2 çıktıları hiç ezilmez.

### Genişletme Küresel Kısıtları

- Yukarıdaki tüm Wave 2 küresel kısıtları geçerli.
- **Mevcut veri dosyalarına dokunulmaz.** `data/processed/` içinde mevcut hiçbir dosya (manifest ve `validation_*` dahil) yeniden yazılmaz. OneStop yalnız `onestop_*` dosyalarını ve ayrı bir `replication_manifest.json` ekler.
- **Ağır CPU işleri sırayla.**
  - Kapsam: LME, sıcaklık, tam `pytest`.
  - Komut öneki: `nice -n 10 taskset -c 0-7`, `OMP/OPENBLAS/MKL_NUM_THREADS=4`.
  - Boş RAM 800 MB'ın altına düşerse dur, daha az thread'le sür.
- **Modal/Colab işi** her seferinde tahmini maliyetle sorulur; onay yoksa başlatılmaz.
- **Hipotez kilitleri.**
  - **Kilit 1** (Görev 11) ve **Kilit 2** (Görev 16) tarihli, ayrı commit'lerdir.
  - İkisi de replikasyon PPP'si hesaplanmadan önce yapılır.
  - `outputs/replication/lme_cv/` klasörü Kilit 2'den önce oluşturulmaz.
  - Surprisal çıkarımı kilit gerektirmez.
- **BOS.**
  - OLMo aileleri `100257` ile kilitli kalır.
  - Tülu/Llama `128000` (`<|begin_of_text|>`) kullanır.
  - `raw` mod tüm ailelerde tek tip.
- **Tülu 3 sabitleri** (HF `config.json`, 10 Ara 2026):
  - `model_type="llama"`, `vocab_size=128264`, `max_position_embeddings=131072`, `bos_token_id=128000`, `bf16`.
  - Base `meta-llama/Llama-3.1-8B` gated. Lisans kabul edildi, ancak yerel token'da gated okuma izni de gerekiyor.
- **Doğrulayıcı test (Kilit 1 ile aynı):**
  - Gözlem başına $\Delta LL = \text{loglik}_{M1} - \text{loglik}_{M0}$; satırlar `row_uid` ile hizalanır.
  - Korpus başına kontrast $d_i = \tfrac12(\Delta LL^{\text{DPO}}_i + \Delta LL^{\text{RLVR}}_i) - \Delta LL^{\text{SFT}}_i$.
  - GA ve p: küme bootstrap B = 2000 ve işaret çevirmeli permütasyon B = 5000, `seed = 42`; mevcut `lme_cv.cluster_bootstrap_delta` / `cluster_permutation_pvalue` kullanılır.
  - Kollar:
    - (a) `olmo2_7b` × onestop;
    - (b) `olmo3_7b` × onestop;
    - (c) `tulu3_8b` × {provo, geco, meco_en, onestop}: korpus tahminleri rastgele etkili meta-analizle birleştirilir (Kilit 1, `a7fce07`): Paule–Mandel τ², Hartung–Knapp GA/p ($df = k-1$, $q^* = \max(1, q)$), sabit etki duyarlılığı; $k < 3$ → yalnız betimsel.
  - Test iki yönlü, α = .05; 3 kol arasında Holm.
  - Eş koşullar:
    - ort(DPO, RLVR) − Base < 0;
    - SFT − Base için TOST, **mutlak** sınır $\Delta = 0.13 \times 10^{-3}$: %90 GA ⊂ ±Δ → `neutral`; %95 GA 0'ı dışlar → `not_neutral`; aksi `inconclusive`.
  - Kol sonucu üç sınıflı (`replicated` / `not_replicated` / `inconclusive`): replicated = $C<0$ ve Holm-$p<.05$; not_replicated = kayıp $L=-C$'nin %95 GA üst sınırı $< \theta_{33}$ ya da anlamlı $C>0$; $\theta_{33} = 1.52 \times SE_{\text{keşif}}$ (keşif $C$ meta-tahmininin SE'si, OLMo-2/3 × provo/geco/meco_en, $k=6$).
  - Kol başına %80 güçte saptanabilir en küçük kayıp: $2.8 \times SE$.
  - Göreli kayıp korpus başına $L/\text{PPP}_{\text{Base}}$; kol (c)'de aynı meta ağırlıklarıyla birleştirilir; Base PPP ortak satırlarda hesaplanır.
  - Keşif verisindeki aynı kontrast "keşif tahmini" olarak ayrıca hesaplanır ve doğrulayıcı teste katılmaz.
- **OneStop.**
  - Kapsam: Ordinary Reading (180 okur), yalnız ilk okuma.
  - CV ve küme birimi makale (`article_id`, 30 makale, K = 10).
  - Zorluk düzeyi M0 ve M1'e sabit etki olarak girer.
  - Alt örnekleme yapılmaz.
- **Commit'lerde ajan imzası yok** (Co-Authored-By, Claude-Session). Yapısal ve davranışsal değişiklikler ayrı commit.

### Genişletme İnceleme Odağı

1. **Satır hizalaması.** Aşamalar arasında `row_uid` kümesi farklıysa (başarısız fold ya da farklı filtre yüzünden), kontrast yalnız ortak satırlarda hesaplanmalı ve düşen satır sayısı çıktıya yazılmalı. Sessiz `NaN` ya da yanlış hizalama olmamalı.
2. **OneStop CV sızıntısı.** Aynı makalenin Adv ve Ele sürümleri ya da aynı makalenin farklı paragrafları, aynı katta hem eğitim hem test tarafına düşmemeli. Küme bootstrap da makale düzeyinde örneklemeli.
3. **Çift BOS.** Llama tokenizer'ı `add_special_tokens=True` iken kendi BOS'unu ekler. `raw` önek `[128000]` ile metin token'ları birleşince dizide yalnız bir BOS kalmalı.
4. **Tülu ve Base tokenizasyonu; özel token kütlesi.**
   - Düz metin dört checkpoint'te aynı token kimliklerine bölünmeli.
   - Tülu'nun 8 ek çıktı kimliğine (`<pad>` 128256 + 7 dolgu satırı 128257–128263; 11 Ara düzeltmesi: sohbet işareti değildir) düşen toplam olasılık $< 10^{-5}$ olmalı.
5. **OneStop bellek yükü ve Wave 1 bütünlüğü.**
   - Gözlem sayısı GECO'nun birkaç katı olabilir. Julia işçisi 15 GB WSL'de bellek dışına çıkmamalı; çıkarsa önce thread düşürülür, alt örnekleme yapılmaz.
   - Mevcut `data/processed/*` ve `outputs/{inference,validation_logits,pilot,lme_cv,temperature}/*` dosyalarının SHA-256'sı değişmemeli.

### Genişletme Dosya Yapısı

| Dosya | Sorumluluk | Görev |
|---|---|---|
| `docs/research-plan.md` §4 | Kilit 1 ve Kilit 2 metinleri | 11, 16 |
| `src/posttrain_rt/contrasts.py`, `scripts/run_contrasts.py`, `tests/test_contrasts.py` | Hücre ΔLL yükleme, aşama kontrastları, meta-tahmin, Holm, TOST, doğrulayıcı test | 12, 17 |
| `src/posttrain_rt/config.py`, `scripts/run_{inference,lme_cv,temperature}.py`, `CLAUDE.md`, `tests/test_config.py` | `tulu3_8b` ailesi, Llama BOS, CLI aile seçenekleri | 13 |
| `src/posttrain_rt/corpora.py`, `src/posttrain_rt/lme_cv.py`, `scripts/prepare_corpora.py`, `scripts/run_lme_cv.py`, `tests/test_corpora_onestop.py` | `load_onestop`, `prepare_replication_corpus`, OneStop makale gruplaması ve zorluk kovaryatı | 14 |
| `src/posttrain_rt/extras.py`, `scripts/run_extras.py`, `tests/test_extras.py` | Keşifsel ekler | 18 |

---

### Görev 11: Replikasyon Kilit 1 (Birincil Hipotez, Şimdi)

**Dosyalar:** `docs/research-plan.md` §4 madde 1'e "Kilit 1 (YYYY-MM-DD)" alt başlığı eklenir.

- [x] **Adım 1: Kilit metnini yaz.** Üç bölüm içerir:
  - **Hipotez.**
    - H-R1: Her kolda ort(DPO, RLVR) − SFT < 0 (göz takibi `first_pass` PPP).
    - H-R2 (eş koşul): ort(DPO, RLVR) − Base < 0.
    - H-R3 (eş koşul): SFT − Base nötr (TOST ±%5 Base PPP).
  - **Test.**
    - Doğrulayıcı test tanımı, Küresel Kısıtlar'daki madde birebir.
    - Veri: kollar (a)–(c), OneStop kuralları.
  - **Başarı ölçütü ve yorum.**
    - Birincil: aynı yön ve Holm-$p < .05$.
    - İkincil: göreli kayıp (% Base PPP) ve keşif %95 GA'sıyla örtüşme.
    - 2×2 karar matrisi (§4.3 madde 2).
    - "Sonuç ne çıkarsa çıksın ayrı katman olarak raporlanır" cümlesi.
- [x] **Adım 2: F'ye göster, onay al.** Doğrula: `outputs/replication/lme_cv/` yok; `outputs/replication/` altında hiçbir PPP dosyası yok.
- [x] **Adım 3: Commit.** (`a7fce07`) Yalnız bu değişiklik girer. Mesaj: `docs(research-plan): lock replication hypothesis 1 before any replication data (YYYY-MM-DD)`.

### Görev 12: Doğrulayıcı Test, Meta-Tahmin ve Ardışık Aşama Kontrastları (`contrasts.py`)

**Dosyalar:**
- Oluştur: `src/posttrain_rt/contrasts.py`, `scripts/run_contrasts.py`, `tests/test_contrasts.py`
- Düzenle (yapısal, ayrı commit): `scripts/run_lme_cv.py:471` `_extract_valid_m1_m0_obs` → `src/posttrain_rt/lme_cv.py` içinde public `extract_valid_m1_m0_obs`. Davranış değişmez, çağıran güncellenir.

**Arayüzler:**
- Tüketir:
  - `lme_cv.extract_valid_m1_m0_obs(frame_df, obs_ll_df, job_results) -> pd.DataFrame`;
  - `lme_cv.cluster_bootstrap_delta(diffs, clusters, n_boot, seed) -> dict[str, float]`;
  - `lme_cv.cluster_permutation_pvalue(diffs, clusters, n_perm, seed) -> float`.
- Üretir:
  - `load_cell_delta(run_dir: Path) -> pd.DataFrame` → sütunlar `row_uid:int64`, `cluster:str`, `delta_ll:float64`.
  - `stage_contrast(cells: Mapping[StageName, pd.DataFrame], weights: Mapping[StageName, float]) -> pd.DataFrame` → ortak `row_uid` üzerinde $\sum_s w_s \Delta LL_s$; sütunlar `row_uid`, `cluster`, `d`; `attrs["n_dropped_rows"]`.
  - `contrast_stats(d: pd.DataFrame, base_ppp: float | None, n_boot=2000, n_perm=5000, seed=42) -> dict[str, float]` → `estimate, ci_low, ci_high, ci90_low, ci90_high, se, p_perm, rel_to_base`.
  - `random_effects_meta(estimates: np.ndarray, ses: np.ndarray) -> dict[str, float]` → DerSimonian–Laird τ², Hartung–Knapp GA; `estimate, ci_low, ci_high, p, tau2, i2`.
  - `holm(pvalues: Sequence[float]) -> list[float]`.
  - `tost_neutral(ci90_low: float, ci90_high: float, margin: float) -> bool`.
  - `confirmatory_test(runs_root: Path, arms: Sequence[Arm]) -> pd.DataFrame`, burada `Arm = (name, family, corpora)`. Satır başına kol; sütunlar `arm, family, corpora, estimate, ci_low, ci_high, p, p_holm, pref_minus_base, sft_minus_base, sft_neutral_tost, rel_loss_pct, n_obs, n_clusters, n_dropped_rows`.
  - `sequential_contrasts(runs_root, families, corpora) -> pd.DataFrame` → korpus × aile × {`sft-base`, `dpo-sft`, `rlvr-dpo`, `pref-sft`}.
  - CLI: `scripts/run_contrasts.py --runs-root <dir> --out-dir <dir> --mode {confirmatory,discovery}`.
    - `confirmatory`: kollar (a)–(c) → `confirmatory_test.csv`.
    - `discovery`: aile başına keşif korpusları → `discovery_estimate.csv` + `sequential_contrasts.csv`.

- [x] **Adım 1: Başarısız testleri yaz** (`tests/test_contrasts.py`).
  - `test_stage_contrast_weights_mean_dpo_rlvr_minus_sft`: 4 satırlık sentetik hücreler, ağırlıklar `{"dpo": .5, "rlvr": .5, "sft": -1}` → `d == 0.5*(a+b)-c` birebir.
  - `test_stage_contrast_aligns_on_common_row_uid_and_reports_dropped`: SFT'de 1 satır eksik → 3 satır kalır, `n_dropped_rows == 1`.
  - `test_random_effects_meta_homogeneous_tau2_zero`: eşit tahminler → `tau2 == 0`; tahmin sabit etkiye eşit.
  - `test_random_effects_meta_known_values`: elle hesaplanmış 4 çalışmalık örnek (DL τ² + HK GA), `abs < 1e-6`.
  - `test_holm_two_and_three`: (0.01, 0.04) → (0.02, 0.04); (0.01, 0.02, 0.03) → (0.03, 0.04, 0.04).
  - `test_tost_neutral_margin`: (−0.01, 0.02) ve margin 0.05 → True; (−0.06, 0.02) → False.
  - `test_load_cell_delta_matches_existing_summary` (`@pytest.mark.slow`): `outputs/lme_cv/runs/primary__geco__olmo2_7b__dpo__primary` için `delta_ll.mean()` ile `summary_primary.csv` `ppp` farkı `< 1e-9`.
- [x] **Adım 2: Testlerin başarısız olduğunu doğrula.** Komut: `<global_venv>/bin/pytest tests/test_contrasts.py -m ""`. Beklenen: `ImportError` / FAIL.
- [x] **Adım 3: Yapısal commit.** `_extract_valid_m1_m0_obs` taşınır; `pytest tests/test_lme_cv.py` yeşil kalır. Mesaj: `refactor(lme_cv): expose extract_valid_m1_m0_obs for reuse`.
- [x] **Adım 4: Uygula.** Bootstrap ve permütasyon mevcut `lme_cv` fonksiyonlarıyla yapılır. Holm, DL ve HK birkaç satırlık yerel uygulamalardır; yeni bağımlılık eklenmez.
- [x] **Adım 5: Kapıları çalıştır.** `pytest tests/test_contrasts.py -m ""`, `ruff check . scripts`, `mypy`, `mypy scripts` → hepsi yeşil.
- [x] **Adım 6: Keşif tahminini koştur** (sıcaklık koşusu bittikten sonra).
  - Komut: `nice -n 10 taskset -c 0-7 <global_venv>/bin/python scripts/run_contrasts.py --mode discovery --runs-root outputs/lme_cv/runs --out-dir outputs/contrasts`
  - Doğrula: GECO `dpo-sft` nokta tahmini `wave2-findings.md` §3 ile tutarlı (olmo2 ≈ −0.23, olmo3 ≈ −0.37 ×10⁻³).
- [x] **Adım 7: Davranışsal commit.** Mesaj: `feat(contrasts): add confirmatory test, meta-estimate and stage contrasts`.

### Görev 13: Tülu 3 8B Checkpoint Kaydı ve Aile Başına BOS

**Dosyalar:**
- Düzenle: `src/posttrain_rt/config.py`, `scripts/run_inference.py:59`, `scripts/run_lme_cv.py:220`, `scripts/run_temperature.py:37,98`, `CLAUDE.md` (Deney Değişmezleri, BOS satırı).
- Test: `tests/test_config.py`, `tests/test_token_align.py`.

**Arayüzler (Üretir):**
- `FamilyName = Literal["olmo2_7b", "olmo3_7b", "tulu3_8b"]`.
- `CheckpointSpec.model_type: Literal["olmo2", "olmo3", "llama"]`.
- `LLAMA_BOS_TOKEN_ID: int = 128000`.
- `DISCOVERY_FAMILIES = ("olmo2_7b", "olmo3_7b")`, `REPLICATION_FAMILIES = ("tulu3_8b",)`.
- CLI `--family` seçenekleri: `get_args(FamilyName) + ("all",)`. `all` yalnız `DISCOVERY_FAMILIES`'i kapsar, böylece mevcut Wave 2 komutlarının davranışı değişmez.
- 4 yeni `CheckpointSpec`:

  | Aşama | Repo | `has_chat_template` | `chat_family` |
  |---|---|---|---|
  | base | `meta-llama/Llama-3.1-8B` | `False` | `"none"` |
  | sft | `allenai/Llama-3.1-Tulu-3-8B-SFT` | `True` | `"tulu3"` |
  | dpo | `allenai/Llama-3.1-Tulu-3-8B-DPO` | `True` | `"tulu3"` |
  | rlvr | `allenai/Llama-3.1-Tulu-3-8B` | `True` | `"tulu3"` |

  - `vocab_size`: Tülu checkpoint'lerinde 128264. Base'de Adım 1'de okunan değer (beklenen 128256).
  - Hepsinde `max_position_embeddings=131072`, `bos_token_id=128000`.

- [x] **Adım 1: Ön koşulları doğrula.**
  - Yerel HF token'ında "public gated repos" okuma izni açık olmalı. Doğrulama: `config.json` isteği 200 döner. 403 dönerse F'ye bildir.
  - Base'in `vocab_size` değerini oku ve sabitle.
  - `allenai/Llama-3.1-Tulu-3-8B` model kartında, RLVR'nin DPO checkpoint'i üzerine uygulandığını ve ek ağırlık birleştirme olmadığını doğrula. Tek cümleyle not et.
- [x] **Adım 2: Başarısız testleri yaz.**
  - `test_tulu3_registry_four_stages`: `iter_checkpoints("tulu3_8b")` 4 kayıt döndürür; hepsinde `bos_token_id == 128000`.
  - `test_cli_all_family_is_discovery_only`: `all` yalnız OLMo ailelerine açılır.
  - `test_raw_prefix_single_bos_llama` (`@pytest.mark.slow`): önek + metin kodlamasında `128000` tam bir kez geçer.
  - `test_tulu_tokenization_matches_base_on_plain_text` (`@pytest.mark.slow`): 3 Provo pasajında 4 tokenizer aynı kimlik dizisini üretir.
- [x] **Adım 3: Testlerin başarısız olduğunu doğrula.**
- [x] **Adım 4: Uygula.** `CLAUDE.md` BOS satırını şöyle güncelle: "OLMo: `BOS_TOKEN_ID = 100257`; Tülu/Llama replikasyonu: `128000`; `raw` tüm ailelerde tek tip".
- [x] **Adım 5: Kapılar ve commit.** Hedefli testleri `pytest -m ""` ile koş, ardından tam `pytest`, `ruff` ve iki `mypy`. Commit mesajı: `feat(config): add Tulu 3 8B replication chain with Llama BOS`.

### Görev 14: OneStop Adaptörü, Makale Gruplaması ve Zorluk Kovaryatı

**Dosyalar:**
- Düzenle: `src/posttrain_rt/config.py`, `src/posttrain_rt/corpora.py`, `src/posttrain_rt/lme_cv.py`, `scripts/prepare_corpora.py`, `scripts/run_lme_cv.py` (`_build_model_specs`).
- Test: `tests/test_corpora_onestop.py`, `tests/test_lme_cv.py`.

**Arayüzler:**
- Tüketir:
  - `finalize_corpus_tables(staged, corpus, modality, cfg)`;
  - `_build_eye_tracking_staged`, `_compute_line_flags`;
  - `_download_file_atomic`, `_iter_osf_files`, `_write_parquet_atomic`;
  - `apply_cleaning_filters`.
- Üretir:
  - `CorpusName` içine `"onestop"`.
  - `REPLICATION_CORPORA: tuple[CorpusName, ...] = ("onestop",)`. `OPEN_CORPORA` değişmez.
  - Makale anahtarı `b<batch>a<article_id>` (OSF `article_id` yalnız `article_batch` içinde tekil; 30 makale = 30 grup). `text_id` biçimi: `f"b{batch}a{article_id}__{paragraph_id}__{level}"`, burada `level` ∈ {`adv`, `ele`}.
  - `load_onestop(raw_dir: Path, cfg: CleaningConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`.
  - `prepare_replication_corpus(corpus: CorpusName, project_root: Path, raw_dir: Path, processed_dir: Path, cfg: CleaningConfig, force: bool = False) -> dict[str, object]`. Yalnız `onestop_{rt,texts,passages}.parquet` ve `replication_manifest.json` yazar.
  - `lme_cv` içinde onestop için iki kural:
    - `group_id = text_id.split("__")[0]` (makale);
    - ek sabit etki `is_advanced` (`level == "adv"`, 0/1; standardize edilmez). `run_lme_cv._build_model_specs` bu sütunu yalnız onestop'ta M0 ve M1'e ekler.
  - CLI: `scripts/prepare_corpora.py --replication onestop`.

- [x] **Adım 1: Keşif (spike), kod yok.**
  - OSF `2prdq` dosya listesini al ve toplam boyutu raporla. 10 GB'ı aşıyorsa indirmeden önce **sor**.
  - IA/kelime düzeyi raporu ve paragraf metinlerini indir.
  - Sütun eşlemesini bu adımın altına yaz:
    - katılımcı, makale, paragraf, düzey, kelime sırası, kelime;
    - `first_pass`, `go_past`, `total`, atlama;
    - Ordinary Reading bayrağı, ilk okuma bayrağı.
  - Doğrula: Ordinary Reading alt korpusunda 180 katılımcı ve 30 makale çıkıyor; gözlem sayısı kaydedildi.
- [x] **Adım 2: Başarısız testleri yaz.** Ham şemaya uyan küçük bir CSV fikstürüyle:
  - `test_load_onestop_filters_ordinary_first_reading`
  - `test_load_onestop_text_id_article_paragraph_level`
  - `test_load_onestop_schema_matches_rt_columns` (`RT_COLUMNS`, `TEXTS_COLUMNS` ve `PASSAGES_COLUMNS` birebir)
  - `test_prepare_replication_corpus_leaves_existing_processed_untouched`: önceden var olan sahte `provo_rt.parquet` ve `corpora_manifest.json` dosyalarının SHA-256'sı değişmez.
  - `test_onestop_group_id_is_article_and_folds_never_split_article`: aynı makalenin adv/ele ve farklı paragrafları aynı katta kalır (İnceleme Odağı #2).
  - `test_onestop_model_specs_include_is_advanced_only_for_onestop`
- [x] **Adım 3: Testlerin başarısız olduğunu doğrula.**
- [x] **Adım 4: Uygula.** Temizlik `apply_cleaning_filters` ile aynıdır. K = 10, `_resolve_n_splits` varsayılanı.
- [x] **Adım 5: Kapılar, gerçek hazırlık ve commit.**
  - Kapılar yeşil olmalı.
  - Hazırlığı koş: `prepare_corpora.py --replication onestop`.
  - Doğrula: 3 `onestop_*.parquet` dosyası ve `replication_manifest.json` var (çift kör temiz); mevcut `data/processed/*` SHA-256'ları değişmedi.
  - Commit mesajı: `feat(corpora): add OneStop replication adapter with article-level grouping`.

### Görev 15: Replikasyon Surprisal Çıkarımı (Modal)

**Dosyalar:** Kod değişikliği yok.

**Arayüzler:**
- Tüketir: Görev 13 kaydı, Görev 14 `onestop_*` dosyaları, `scripts/run_inference.py --backend modal`.
- Üretir:
  - `outputs/replication/inference/{family}/{stage}/{corpus}.parquet` + `.manifest.json`;
  - `outputs/replication/validation_logits/tulu3_8b/{stage}/val_logits.npz`.

- [x] **Adım 1: Maliyet tahmini çıkar ve SOR.** (F onayı 2026-12-10: ≈1,5–2 L4 GPU-saati, ~2–4 $)
  - İş listesi:
    - `tulu3_8b` × 4 × {provo, geco, meco_en, natural_stories, onestop}, val logits dahil;
    - OLMo × 4 × onestop, `--no-val-logits` ile.
  - Wave 1 Modal sürelerinden GPU saatini ve maliyeti tahmin et; F'ye sor. **Onay yoksa dur.**
- [x] **Adım 2: Tülu çıkarımını koş.** Komut: `run_inference.py --backend modal --gpu auto --prompt-mode raw --family tulu3_8b --corpora provo geco meco_en natural_stories onestop --outputs-dir outputs/replication`
- [x] **Adım 3: OLMo × OneStop çıkarımını koş.** Komut: `run_inference.py --backend modal --gpu auto --prompt-mode raw --family all --corpora onestop --no-val-logits --outputs-dir outputs/replication`
- [x] **Adım 4: Doğrula.**
  - 28 Parquet ve 4 `val_logits.npz` var; manifest SHA'ları ve satır sayıları geçerli.
  - Tülu kelime PPL'si aşama boyunca yalnız tanı amaçlı raporlanır; PPP hesaplanmaz.
  - Tülu `val_logits.npz` üzerinde kimlik 128256–128263 olan ek çıktı kimliklerinin (`<pad>` + 7 dolgu satırı; 11 Ara düzeltmesi) toplam softmax kütlesi, token başına ortalama ve maksimum olarak $< 10^{-5}$.
  - `outputs/inference/` ve `outputs/validation_logits/` altındaki SHA-256'lar değişmedi.
  - **Sonuç (10 Ara):** 28 Parquet + 4 npz; manifest SHA ve satır sayıları eşleşiyor; Wave 1'in 40 dosyası değişmedi. Tülu kelime PPL'si ($2^{\bar s}$, tanı) Base→RLVR: Provo 21.7→29.4, GECO 7.5→15.6, MECO-EN 6.0→9.5, Natural Stories 11.0→16.6, OneStop 17.9→24.2. Özel token kütlesi token başına ortalama 4.1–4.5e-6 (< 1e-5); maksimum 2.9–3.6e-4 (LME'ye giren konumlarda da), F kararıyla (10 Ara) ölçüt ortalama üzerinden uygulandı, yeniden normalize edilmedi.

### Görev 16: Replikasyon Kilit 2 (H3 Mekanizma Maddesi)

**Ön koşul:** Görev 10 Adım 3 (H3) tamam ve `outputs/replication/lme_cv/` yok.

- [x] **Adım 1: Kilit 2 metnini yaz.** `docs/research-plan.md` §4'e "Kilit 2 (YYYY-MM-DD)" eklenir. İçerik: H3 bulgusundan türeyen yönlü tahmin, yani kalibrasyonla geri kazanılan pay ile artık yapısal payın beklenen yönü/eşiği. Bu tahmin Tülu 3 için ikincil doğrulama hipotezidir. Test: Görev 17 Adım 3.
- [x] **Adım 2: F'ye göster, onay al, commit et.** (`b4e3dab`, 12 Ara) Commit mesajı: `docs(research-plan): lock replication hypothesis 2 (mechanism) before replication analysis (YYYY-MM-DD)`.

### Görev 17: Replikasyon LME/CV ve Doğrulayıcı Test

**Ön koşul:**
- Görev 11, 15 ve 16 tamam.
- Yerel sıcaklık koşusu bitmiş (CPU işleri sırayla).

**Çıktılar:** `outputs/replication/{lme_cv,contrasts,temperature}/`

- [x] **Adım 1: LME/CV'yi koş.**
  - Tülu: `nice -n 10 taskset -c 0-7 <global_venv>/bin/python scripts/run_lme_cv.py --suite primary --family tulu3_8b --corpora provo geco meco_en natural_stories onestop --inference-dir outputs/replication/inference --out-dir outputs/replication/lme_cv --work-dir outputs/replication/lme_cv/runs --skip-minimal-chat --julia-bin <julia>`
  - OLMo × OneStop: aynı komut, `--family all --corpora onestop` ile.
  - Bitiş işaretini SDD `logs/` altına `.end` olarak yaz. Koşu düşerse aynı komutla sürdür.
  - Doğrula: 28 hücre var ve hepsinde `n_failed_folds == 0`. ✅ Doğrulandı. Yöntem notu: `run_lme_cv.py` özet CSV'yi koşu başına baştan yazdığı için iki koşu ayrı `--out-dir`'e yazıldı (`lme_cv/`, `lme_cv/olmo_onestop/`); Julia `runs` ortaktır.
- [x] **Adım 2: Doğrulayıcı testi koş.**
  - Komut: `run_contrasts.py --mode confirmatory --runs-root outputs/replication/lme_cv/runs --out-dir outputs/replication/contrasts`
  - Doğrula: `confirmatory_test.csv` var.
  - Sonucu kilitli ölçüte ve 2×2 matrise göre tek cümleyle not et.
  - Sonuç: OLMo-2 ve Olmo-3 × OneStop kolları replike etti ($C$ = −0,228 / −0,137 ×10⁻³, $p_{\text{Holm}}$ = 0,0008 / 0,0006), Tülu 3 meta kolu belirsiz ($C$ = −0,331 [−0,717; +0,055], $p$ = 0,072) → 2×2: etki yeni göz takibi korpusuna genelleniyor, ön eğitim genellemesi belirsiz; Kilit 2 ön koşulu sağlanmadığından H3-R tanımsız.
- [~] **Adım 3 (Kilit 2'ye bağlı): H3 replikasyonu.** Koşu sürüyor; H3-R tanımsız olduğundan sonuçlar yalnız betimleyici raporlanır.
  - Komut: `run_temperature.py --family tulu3_8b --corpora provo geco meco_en onestop --outputs-dir outputs/replication`
  - `needs_tail_scan == True` ise Modal için **sor**.
- [x] **Adım 4 (keşifsel, opsiyonel): OneStop `go_past`.** Erken ve geç ölçütün ayrışmasını sınar. **Atlandı (varyant filtresi yok; açık soru).**
  - `run_lme_cv.py` varyant filtresi olmadan tüm duyarlılık takımını koşuyorsa bu adımı atla ve "açık soru" olarak not et.

### Görev 18: Keşifsel Ek Analizler (Mevcut Veriyle)

Makalede "sonradan eklenmiş, keşifsel" etiketiyle raporlanır.

**Dosyalar:**
- Oluştur: `src/posttrain_rt/extras.py`, `scripts/run_extras.py`, `tests/test_extras.py`
- Çıktılar: `outputs/extras/{meta_estimate,base_signal_vs_loss,generation_calibration,base_stage_correlation}.csv`

**Arayüzler:**
- Tüketir:
  - Görev 12: `random_effects_meta`, `stage_contrast`, `contrast_stats`;
  - `outputs/lme_cv/summary_primary.csv`;
  - `outputs/inference/{family}/{stage}/{corpus}.parquet`.
- Üretir:
  - `base_signal_vs_loss(summary: pd.DataFrame) -> pd.DataFrame`;
  - `generation_calibration(summary) -> pd.DataFrame`: korpus başına (olmo3 Base − olmo2 Base) ile kayıp arasındaki oran;
  - `base_stage_correlation(inference_root, families, corpora) -> pd.DataFrame`: geçerli kelimeler üzerinde Pearson $r$ ve Spearman $\rho$;
  - `meta_estimate`: aile ve aşama başına, keşif göz takibi korpusları (provo, geco, meco_en) üzerinden.

- [x] **Adım 1: Başarısız testleri yaz.**
  - `test_base_stage_correlation_identity_is_one`
  - `test_generation_calibration_geco_ratio`
  - `test_base_signal_vs_loss_columns`
- [x] **Adım 2: Testlerin başarısız olduğunu doğrula.**
- [x] **Adım 3: Uygula.**
- [x] **Adım 4: Kapıları çalıştır, sonra koş.** Komut: `run_extras.py --out-dir outputs/extras`. Doğrula:
  - 4 CSV var.
  - GECO oranı `research-plan.md` §1 (Keşifsel ekler satırı) ile tutarlı: 0.94'e karşı 0.45–0.55.
  - Çift kör tarama temiz.
- [x] **Adım 5: Commit.** Mesaj: `feat(extras): add exploratory meta-estimate, base-signal, generation calibration and profile correlation`.

### Görev 19: Wave 2 Kapanışı (Notlar, Kapılar, Temizlik)

- [ ] **Adım 1: H3 çıktılarını doğrula.** `outputs/temperature/` altındaki 4 dosya var. `needs_tail_scan == True` ise Modal için **sor** (Görev 10 Adım 3).
- [ ] **Adım 2: Notları güncelle.**
  - `docs/notes/wave2-findings.md`:
    - H3 bölümü: toplamsal ayrıştırma, $\text{Base}_{T^*}$, eşit-PPL, matris eşlemesi;
    - keşif tahmini (Görev 12);
    - replikasyon ve 2×2 yorum (Görev 17);
    - keşifsel ekler (Görev 18).
  - `docs/notes/project-status.md`: hipotez durumu (§1), faz ve durum bölümleri (§2–§3), bulgular (§5), sentez (§6).
  - `docs/research-plan.md`: Güncel Proje Durumu, Hafta 4, WP4.1–4.2, WP4.5, §7.1.
  - Ortak kural: her sayı bir çıktı dosyasından alınır; belirsiz yorumlar "açık soru" olarak yazılır.
- [ ] **Adım 3: Scratchpad brifingini güncelle.** `f1-proje-durumu.md` final sayılarla, çift kör temiz.
- [ ] **Adım 4: Kapıları çalıştır.**
  - `pytest`, `pytest -m julia`, `ruff check . scripts`, `mypy`, `mypy scripts`.
  - Çift kör grep (ev dizini yolu `/home/`, yazar/kullanıcı adları, kurum alan adı) → 0 eşleşme. Taranacak yerler:
    - `outputs/{lme_cv,temperature,contrasts,extras}/*.{csv,md}`
    - `outputs/replication/**/*.{csv,md,json}`
    - `outputs/diagnostics/linguistics_summary.csv`
    - `data/processed/replication_manifest.json`
    - `docs/research-plan.md`, `docs/notes/*.md`
- [ ] **Adım 5: Commit'ler.** Ayrı commit'ler: (1) doküman + plan onay kutuları, (2) notlar. Sonunda `git status` temiz.
- [ ] **Adım 6: Temizlik.**
  - `SDD/progress.md` içindeki kalıcı ertelenmiş notları `project-status.md` §9'a taşı.
  - Ardından `.superpowers/sdd/2026-12-10-f1-wave2-implementation/` klasörünü sil.
- [ ] **Adım 7: SOR ve DUR.**
  - PR açılıp `main`'e merge edilsin mi?
  - Şunlar ayrı iş olsun mu?
    - (a) Julia cache anahtarı `fit_lme.jl`/`julia_env`'i hash'lemiyor.
    - (b) $T_{\text{eq}}$ kök kenar durumu (`temperature.py:900-916`).
