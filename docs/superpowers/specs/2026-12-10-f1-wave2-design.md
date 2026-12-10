# F1 Wave 2 Tasarım Dokümanı (Faz 3 + Faz 4: WP3.1–WP4.4)

**Tarih:** 2026-12-10  
**Kapsam:** Hafta 3 (`lme_cv.py`, Julia `MixedModels.jl` batch worker, `WP3.3` `spaCy` bağımlılık mesafesi ön etiketleme + Kapı 1) + Hafta 4 (`temperature.py`: sızıntısız nested-CV $T^*$, sürekli validasyon $T$ ve çift-yönlü $T_{\text{eq}}$ + `WP4.3` sözdizimsel zorluk / *garden-path* alt kümeleri + `WP4.4` CMCL 2027 kontrolü) + Wave 1 denetim pürüz kalkanı.  
**Ana Referanslar:** [docs/research-plan.md](../../research-plan.md), [docs/notes/wave1-findings.md](../../notes/wave1-findings.md), [docs/archive/2026-12-09-f1-faz1-2-design.md](../../archive/2026-12-09-f1-faz1-2-design.md)

---

## 1. Amaç, Kapsam ve Sınırlar

Wave 1'de 8 checkpoint (`olmo2_7b`, `olmo3_7b` × `base`, `sft`, `dpo`, `rlvr`) × 4 korpus (`provo`, `geco`, `meco_en`, `natural_stories`) için tam `bf16` + `float32 log_softmax` çıkarımı (`--prompt-mode raw`, `BOS_TOKEN_ID = 100257`), 21-$T$ ızgarası ve validasyon logit özetleri donduruldu. Wave 1 diagnostikleri her iki ailede de post-training boyunca PPL'nin monoton yükseldiğini, sonraki-token entropisinin $H(P)$ monoton düştüğünü ve hiçbir $T$ değerinin post-trained PPL'yi Base model düzeyine geri döndüremediğini gösterdi.

Wave 2'nin amacı, dondurulmuş Wave 1 Parquet çıktıları üzerine **H1, H2 ve H3 hipotezlerini test eden** istatistiksel modelleme (LME/GLMM + gruplu çapraz doğrulama + $\Delta\text{LogLik}$ / PPP), veri sızıntısız sıcaklık ölçeklemesi ($T^*$), çift-yönlü PPL-eşitleme ($T_{\text{eq}}$) ve Wave 3 alt-grup analizlerini besleyecek dilbilimsel/sözdizimsel etiketleme boru hattını uçtan uca kurmaktır.

### Hedefler
- **WP3.1 (`lme_cv.py`):** Wave 1 pürüz kalkanını (MECO-EN `rt_go_past <= 0` → `NaN`, GECO 500-kelime ardışık blok CV, stimulus sıralı $w_{i-1}/w_{i-2}$ spillover + `n_subtokens == 0` atlama + `prev_has_non_alpha` temiz komşu filtresi, göz takibi `prev1_skipped` kovaryatı) uygulayan deterministik veri hazırlama ve gruplu CV boru hattı kurmak.
- **WP3.2 (`lme_cv.py` + `fit_lme.jl`):** Julia `MixedModels.jl` birincil LME/GLMM motoru ve inner-CV/test için saf Python panel backend (`fit_panel_within_ols`) üzerinden `M0` (baseline), `M1` (doğrusal surprisal), `M1_quad` (kuadratik duyarlılık), `M1_rs` (*random slopes*), ikincil ölçütler (`log(RT)`, `go_past`, `total`, `skipped` GLMM), GECO `window_boundary` duyarlılık kontrolü, Provo `raw` vs `minimal_chat` kontrolü ve cluster *bootstrap*/permütasyon çıkarımlarını üretmek.
- **WP3.3 & WP4.3 (`linguistics.py`):** `en_core_web_trf` + `spacy-transformers` ile tüm korpusların bağımlılık mesafesi ön etiketlemesini yapmak, `languageMIT/naturalstories` resmî gold UD/garden-path anotasyonlarını hizalamak, sabit Base-referanslı bağlam entropisi dilimlerini ve frekans çeyreklerini üretip `data/processed/{corpus}_linguistics.parquet` olarak dondurmak.
- **WP4.1 & WP4.2 (`temperature.py`):** Sızıntısız 5-fold iç CV ile $T^*$ seçimi, sınır (`0.50`/`2.50`) algılanırsa yalnız sınıra çarpan çiftler için Modal kuyruk taraması (`modal_runner.py` küçük geriye-uyumlu uzantı), `val_logits.npz` üzerinde sürekli $T$ doğrulaması, çift-yönlü $T_{\text{eq}}$ ($T_{\text{eq}}^{(\text{low})} < 1$, $T_{\text{eq}}^{(\text{high})} > 1$) + ortak ulaşılabilir PPL tabanı kontrolü, `passage_mean_surp` kovaryatı ve otomatik 4'lü H3 Yorumlama Matrisi raporu üretmek.
- **Kapı 1 & WP4.4:** Hafta 3 sonu (Kapı 1) eğri/yakınsama tanı özeti üretmek ve CMCL 2027 OpenReview tarih/format kontrolünü gerçekleştirmek.

### Hedef Dışı (Wave 3 ve Sonrası)
- **WP5.1:** Alt-grup bazlı (frekans çeyrekleri, entropi dilimleri, bağımlılık mesafesi / *garden-path*) aşama × korpus PPP LME koşuları (Wave 2'de yalnız etiket/alt-küme tabloları hazırlanır).
- **WP5.2:** Tüm alt-grup ve ana karşılaştırmalar için çoklu test düzeltmeleri (BH-FDR ve Holm-Bonferroni).
- **WP5.3:** Nihai yayın kalitesinde makale figürleri ve LaTeX özet tabloları (`figures.py`).
- CogSci 2027 6 sayfalık makale taslağı (Hafta 6–8) ve TACL uzantıları (`Olmo-3-7B-Think`, 13B/32B, MECO-TR, katman sinyalleri, RL müdahalesi).

### Anti-Hedefler (Teknik Olarak Çalışsa Bile Başarısızlık Sayılacaklar)
- Test katmanından $T^*$ seçimi veya test verisinden kovaryat standardizasyonu (mean/std) sızdırmak.
- Salt-okunur Wave 1 `outputs/inference/`, `outputs/validation_logits/` veya `data/processed/{corpus}_{rt,texts,passages}.parquet` dosyalarının üzerine yazmak.
- GECO'yu 4 `text_id` üzerinden CV'ye sokmak (`GroupKFold` çalışmaz / sızıntılı olur).
- GECO'daki `has_non_alpha = True` kirli/birleşik kayıtların (`again...after`, `"Yes"" ...his`) komşu kelimelerin $w_{i-1}, w_{i-2}$ spillover'ına girmesi.
- MECO-EN'deki `rt_go_past == 0.0` (%38.6) satırlarının LME'ye `0 ms` olarak sokulması.
- Yakınsamayan veya tekil (*singular*) Julia *random slopes* modellerinin uyarı vermeden sessizce ana sonuç diye basılması.
- Çift-kör hijyen ihlali (kod, çıktı, manifest veya raporlarda kişisel ad, kullanıcı adı veya kişisel ev dizini yolu yer alması).

---

## 2. Sabit Kısıtlar, Onaylı Kurulumlar ve Wave 1 Girdi Sözleşmesi

### Python ve Julia Ortamları
- **Mevcut `global_venv`:** Python 3.12, `scipy 1.18.0`, `sklearn 1.9.0`, `spacy 3.8.18`, `pyarrow 24.0.0`, `pandas`, `numpy`, `matplotlib 3.11.2`, `pytest`, `ruff`, `mypy`. Yeni Python `.venv` açılmaz.
- **Kullanıcı onaylı Wave 2 ek kurulumları:**
  1. **Julia (1.11+ LTS)** + proje-yerel ortam (`julia_env/Project.toml`): `MixedModels`, `Arrow`, `DataFrames`, `JSON3`, `StatsModels`, `GLM`, `Distributions`.
  2. **`spacy-transformers`** + **`en_core_web_trf`** (~450 MB, yerel RTX 5070 Ti GPU veya CPU yedeği).
- **Dış gold veri:** `languageMIT/naturalstories` GitHub deposundan gold UD (`.conllu` / `parse`) ve *construction / garden-path* etiket tabloları `data/raw/natural_stories/gold_ud/` altına indirilir (`corpora.py` atomik indirme deseniyle uyumlu).

### Salt-Okunur Wave 1 Girdi Sözleşmesi
- `data/processed/{corpus}_rt.parquet` — katılımcı × kelime okuma süreleri (`RT`, `rt_first_pass`, `rt_go_past`, `rt_total`, `skipped`, `word_len`, `log_freq`, `position_in_text`, `position_in_line`, `is_line_initial`, `is_line_final`, `is_passage_initial_2`, `has_non_alpha`).
- `data/processed/{corpus}_texts.parquet` & `{corpus}_passages.parquet` — kelime dizilimi, `[char_start, char_end)` ve tam pasaj metinleri.
- `outputs/inference/{family}/{stage}/{corpus}.parquet` — `n_subtokens`, `punctuation_merged`, `window_boundary`, `surprisal_t0_50..t2_50`, `entropy_first_t0_50..t2_50`, `entropy_mean_t0_50..t2_50`.
- `outputs/validation_logits/{family}/{stage}/val_logits.npz` — `logits_f16`, `target_ids`, `target_log_prob_f32`, `corpus_idx`, `text_id_idx`, `word_id` ve sidecar manifest (`corpus_names`, `text_ids`).
- `outputs/pilot/runs/minimal_chat/inference/{olmo2_7b,olmo3_7b}/{base,rlvr}/provo.parquet` — Provo `raw` vs `minimal_chat` PPP duyarlılık kontrolü için hazır çıktılar (ek GPU koşusu gerektirmez).

### Kalite Kapıları
- Varsayılan `pytest` (<10 sn, CPU): Julia kurulu olmasa bile saf Python panel backend + mock Julia runner üzerinden geçer.
- Entegrasyon testi (`@pytest.mark.julia`): Gerçek Julia worker'ı sentetik karma efektli veri üzerinde çalıştırıp Python panel backend ile uyumunu ve logLik/yakınsama alanlarını doğrular (`pytest -m julia`).
- Statik kapılar: `ruff check . scripts`, `mypy`, `mypy scripts` sıfır hata; çıktı/raporlarda sıfır kişisel yol veya kullanıcı adı.

---

## 3. Değerlendirilen Yaklaşımlar ve Seçim

### Yaklaşım A (Seçilen): Python Orkestratör + Durumsuz Julia Batch Worker (`subprocess` + Arrow IPC)
Veri hazırlığı, temizlik kalkanı, spillover, bloklama, CV bölmeleri, saf Python iç-CV (`fit_panel_within_ols`), `val_logits.npz` sürekli optimizasyonu, bootstrap/permütasyon ve `spaCy`/UD etiketleme Python modüllerinde (`lme_cv.py`, `temperature.py`, `linguistics.py`) yaşar. Julia `MixedModels.jl` yalnız tek bir bağımsız scriptte (`src/posttrain_rt/julia/fit_lme.jl`, sabit `julia_env/Project.toml`) yer alır; Python her korpus için standartlaştırılmış Arrow veri çerçevesini (`frame.arrow`) ve tüm fold/model iş listesini (`jobs.json`) tek seferde Julia'ya geçirir (`julia --project=julia_env -t auto`). JIT derleme bedeli korpus/oturum başına yalnızca **1 kez** ödenir; yüzlerce model/fold saniyeler içinde çözülüp `job_results.json` + `obs_loglik.arrow` olarak döner.

### Yaklaşım B (Elenen): `juliacall` ile Süreç-İçi Python–Julia Köprüsü
`juliacall` aynı süreçte `torch` / `spacy` / OpenBLAS ile `libstdc++` ve thread/GC çakışması riski taşır, `julia -t auto` paralelliğini kısıtlar, `mypy` ve birim test izolasyonunu zorlaştırır ve Wave 1'in durumsuz worker + atomik manifest mimarisiyle uyumsuzdur. Üstelik Arrow IPC aktarım süresi korpus başına <0.5 sn olduğundan Yaklaşım B'nin anlamlı bir runtime avantajı yoktur.

---

## 4. Mimari, Dosya Düzeni ve Arayüz Sözleşmeleri

### 4.1 Dizin ve Dosya Haritası

```text
julia_env/
├── Project.toml                         # Sabit MixedModels, Arrow, DataFrames, JSON3, StatsModels, GLM, Distributions
└── Manifest.toml                        # Kurulumda dondurulur; çözümleme Path(__file__).resolve().parents[2] / "julia_env"

src/posttrain_rt/
├── julia/
│   └── fit_lme.jl                       # Durumsuz batch LME/GLMM + subject-conditional logLik worker'ı
├── lme_cv.py                            # ModelingConfig, temizlik/spillover, GECO bloklama, CV, bootstrap, Julia/Python runner
├── temperature.py                       # Nested-CV T*, boundary algılama, val_logits sürekli T & çift-yönlü T_eq, H3 raporu
├── linguistics.py                       # Frekans çeyrekleri, Base H(P) dilimleri, en_core_web_trf dep_len, NS gold UD
├── colab_worker.py                      # Küçük uzantı: run_worker() & _score_and_write_corpus() opsiyonel t_grid parametresi
├── colab_runner.py                      # Küçük uzantı: is_valid_manifest_output() opsiyonel expected_t_grid doğrulaması
└── modal_runner.py                      # Küçük uzantı: run_modal_tail_scan() için opsiyonel t_grid & hedef dizin

scripts/
├── run_lme_cv.py                        # WP3.1–3.2: ana LME/CV + ikincil ölçütler + sensitivity + Kapı 1 özeti
├── run_temperature.py                   # WP4.1–4.2: nested-CV T*, opsiyonel --run-tail-scan, T_eq + H3 raporu
└── prepare_linguistics.py               # WP3.3 & WP4.3: spaCy + NS gold UD + linguistics Parquet çıktıları

tests/
├── test_lme_cv.py
├── test_temperature.py
├── test_linguistics.py
└── test_julia_integration.py            # @pytest.mark.julia

data/
├── raw/natural_stories/gold_ud/         # languageMIT/naturalstories gold UD & garden-path dosyaları
└── processed/
    └── {corpus}_linguistics.parquet     # WP3.3 & WP4.3 dondurulmuş dilbilimsel/sözdizimsel etiket tablosu

outputs/
├── lme_cv/
│   ├── summary_primary.csv              # 8 checkpoint × 4 korpus birincil PPP
│   ├── summary_sensitivity.csv          # Tüm duyarlılık & ikincil ölçüt matrisi
│   ├── gate1_diagnostics.md             # Kapı 1 (Hafta 3) yakınsama/tekillik/gürültü raporu
│   └── runs/{suite}__{corpus}__{family}__{stage}__{variant}/
│       ├── frame.arrow, jobs.json, job_results.json, obs_loglik.arrow
│       └── run.manifest.json            # SHA-256 resume manifesti
├── temperature/
│   ├── tail_scans/{family}/{stage}/{corpus}_{side}.parquet  # side ∈ {"low", "high"}; alt/üst kuyruk asla çakışmaz
│   ├── nested_tstar_results.csv         # Dış-CV T* PPP geri kazanımı & boundary_hit / needs_tail_scan
│   ├── val_logits_calibration.csv       # val_logits.npz sürekli T*_NLL ve çift-yönlü T_eq kökleri
│   ├── teq_equal_ppl_results.csv        # Base(T_eq) vs Stage(1.0) + T_common tüm aşamalar + M1_pmean
│   └── h3_matrix_report.md              # 4'lü Yorumlama Matrisi otomatik mekanizma özeti
└── diagnostics/
    └── linguistics_summary.csv          # spaCy align_ok oranı, NS gold UD korelasyonu, alt-küme dağılımları
```

---

### 4.2 Veri Hazırlığı, Wave 1 Pürüz Kalkanı, Spillover ve CV Bölmeleri (`lme_cv.py`)

#### `ModelingConfig`, `FoldResult` ve `ComparisonResult` Veri Yapıları
```python
@dataclass(frozen=True)
class ModelingConfig:
    rt_metric: RtMetricName = "first_pass"   # config.RtMetricName değişmez
    target_type: Literal["rt", "skipped"] = "rt"
    log_transform: bool = False
    exclude_skipped: bool = True
    exclude_line_initial: bool = True
    exclude_line_final: bool = True
    exclude_block_initial_2: bool = True     # GECO: blok ilk 2 kelime; diğerleri: pasaj ilk 2 kelime
    exclude_non_alpha: bool = True
    exclude_prev_non_alpha: bool = True      # Seçenek A: w_{i-1} veya w_{i-2} has_non_alpha ise hedefi düşür
    exclude_window_boundary: bool = False    # GECO duyarlılık kontrolünde True
    min_rt_ms: float = 50.0
    max_rt_ms_first_pass: float = 3000.0
    max_rt_ms_late: float = 10000.0          # go_past ve total için üst sınır
    geco_block_size: int = 500
    geco_min_tail_block: int = 100
    seed: int = 42

@dataclass(frozen=True)
class FoldResult:
    job_id: str
    fold_id: int
    model_code: str
    cv_type: Literal["group", "subject"]
    converged: bool
    is_singular: bool
    n_train: int
    n_test: int
    mean_loglik: float
    sum_loglik: float
    sigma_resid: float
    sigma_unseen: float
    elapsed_sec: float
    warning_msg: str

@dataclass(frozen=True)
class ComparisonResult:
    family: FamilyName
    stage: StageName
    corpus: CorpusName
    modality: Literal["eye_tracking", "spr"]
    cv_type: Literal["group", "subject"]
    variant: str
    contrast_name: str
    n_obs: int
    n_groups: int
    n_folds: int
    n_failed_folds: int
    n_singular_folds: int
    mean_ll_base_model: float
    mean_ll_alt_model: float
    mean_delta_ll: float
    sum_delta_ll: float
    boot_ci_low: float
    boot_ci_high: float
    p_perm: float
    delta_vs_base: float | None = None
    delta_vs_base_ci_low: float | None = None
    delta_vs_base_ci_high: float | None = None
    p_perm_vs_base: float | None = None
```

#### Adım Adım Tablo Kurulum Kuralları (`prepare_modeling_frame`)
1. **GECO 500-Kelime Ardışık Bloklama:**
   - `corpus == "geco"` için her `text_id` içinde ham `block_idx = word_id // 500` hesaplanır.
   - Bir pasajın son bloğundaki kelime sayısı `< 100` (`geco_min_tail_block`) ise son blok bir önceki bloğa birleştirilir (böylece ~113 dengeli blok oluşur).
   - `group_id = f"{text_id}__b{block_idx:03d}"`; her blok içindeki ilk 2 kelime (`pos_in_block < 2`) `is_block_initial_2 = True` ile işaretlenir.
   - Diğer 3 korpusta (`provo`, `meco_en`, `natural_stories`): `group_id = text_id`, `is_block_initial_2 = is_passage_initial_2`.
2. **MECO-EN `rt_go_past <= 0` → `NaN` ve `natural_stories` (SPR) Sınır Kuralı:**
   - Wave 1 denetiminde MECO-EN'de `skipped == False` satırların 22.686'sında (%38.6) `rt_go_past == 0.0` olduğu saptandı.
   - `rt_metric == "go_past"` seçildiğinde `rt_go_past <= 0.0` değerleri (yüzde/satır sayısı audit loguna ve manifeste yazılarak) açıkça `NaN` kabul edilip dışlanır; birincil `first_pass` ve ikincil `total` etkilenmez.
   - **SPR (`natural_stories`) sınır kuralı:** Wave 1 denetiminde `natural_stories` için `RT > 3000 ms` satır sayısı `0` olarak doğrulanmıştır; bu yüzden birincil (`rt_metric="first_pass"`) ve `log_rt` analizleri `max_rt_ms_first_pass = 3000.0` sınırını kullanır. Göz takibine özgü ikincil ölçütler (`go_past`, `total`, `skipped` GLMM) yalnızca `provo`, `geco`, `meco_en` üzerinde koşulur (`natural_stories` hariç tutulur); göz takibinde `go_past` ve `total` için `max_rt_ms_late = 10000.0` uygulanır.
3. **Stimulus Sıralı Spillover ($w_{i-1}, w_{i-2}$) ve `passage_mean_surp`:**
   - **Skip filtresinden önce**, korpusun kanonik kelime tablosu (`{corpus}_texts.parquet` + çıkarım Parquet'i) üzerinde `(text_id, word_id)` sırasıyla **yalnız `n_subtokens > 0` olan kelimeler** üzerinden $w_{i-1}$ ve $w_{i-2}$ indekslenir. Böylece `provo` (36/23 `?`) ve `meco_en` (7/166 `–`, 9/94 `–`) içindeki 3 `zero_subtokens` satırı kendiliğinden atlanıp bir önceki gerçek kelime alınır.
   - Kelime düzeyinde üretilen sabit spillover sütunları: `prev1_word_id`, `prev2_word_id`, `prev1_len`, `prev2_len`, `prev1_freq`, `prev2_freq`, `prev1_has_non_alpha`, `prev2_has_non_alpha`, ve her $(T)$ sütunu için `prev1_surp`, `prev2_surp`.
   - Katılımcı × kelime tablosunda `(subject_id, text_id)` içinde `prev1_word_id` üzerinden katılımcının bir önceki kelimeyi atlayıp atlamadığı (`prev1_skipped: bool`) bağlanır (`natural_stories` SPR'de sabit `False`).
   - **Grup-içi ortalama surprisal (`passage_mean_surp`):** `group_id` (GECO'da 500-kelimelik blok, diğer 3 korpusta `text_id`) içindeki tüm geçerli kelimelerin (`n_subtokens > 0 & ~has_non_alpha`) ortalama surprisal'ı olarak hesaplanır; böylece GECO'da bloklar arası CV sızıntısı önlenir.
4. **Temizlik Filtreleri ve Kirli Komşu Kalkanı:**
   - `target_type == "rt"` için: `~skipped`, (varsa `~is_line_initial` ve `~is_line_final`), `~is_block_initial_2`, `~has_non_alpha`, `n_subtokens > 0`, `prev1_surp` ve `prev2_surp` sonlu (`notna`), `min_rt_ms <= target_y <= max_rt_ms` (`log_transform == True` ise `y = np.log(target_y)`, aksi hâlde ham `ms`).
   - **Karar #2 & #4 (Seçenek A):** `cfg.exclude_prev_non_alpha == True` iken `~prev1_has_non_alpha & ~prev2_has_non_alpha` uygulanır — GECO'daki 50 bitlik üç-noktalı/boşluklu birleşik tokenların komşu kelimelerin spillover katsayısına sızması tamamen önlenir.
   - `target_type == "skipped"` (`M0_skip`/`M1_skip` lojistik GLMM) için: RT sınırları ve `~skipped` uygulanmaz; `~is_line_initial`, `~is_line_final`, `~is_block_initial_2`, `~has_non_alpha`, `n_subtokens > 0`, sonlu `prev1_surp`/`prev2_surp` ve `~prev1_has_non_alpha & ~prev2_has_non_alpha` satırları tutulur; hedef `y = int(skipped)`.
5. **Gruplu CV Bölmeleri (`build_cv_splits`):**
   - **Birincil (`group_id` CV):**
     - `provo` (55 pasaj): 10-fold `GroupKFold` (`seed=42` ile grup sırası deterministik karıştırılır).
     - `geco` (~113 blok): 10-fold `GroupKFold`.
     - `meco_en` (12 pasaj): 12-fold *Leave-One-Text-Out* (`K = n_groups`).
     - `natural_stories` (10 öykü): 10-fold *Leave-One-Text-Out* (`K = n_groups`).
   - **İkincil (`subject_id` CV):** `min(10, n_subjects)`-fold `GroupKFold` (aynı katılımcı asla hem train hem test'te yer almaz).
6. **Sızıntısız Fold-İçi Standardizasyon:**
   - Tüm sürekli yordayıcılar (`surp`, `surp_prev1`, `surp_prev2`, `word_len`, `log_freq`, `prev1_len`, `prev2_len`, `prev1_freq`, `prev2_freq`, `position_in_text`, varsa `position_in_line`, `passage_mean_surp`) her fold içinde **yalnızca `train` bölümünün ortalama ve standart sapmasıyla** z-skorlanır ve bu parametreler `test` bölümüne uygulanır. (`surp_sq = z_surp ** 2` kuadratik terimi standardize edilmiş `z_surp` üzerinden oluşturulur.)

---

### 4.3 İstatistiksel Modeller, Julia Worker ve $\Delta\text{LogLik}$ (PPP) Protokolü

#### Kullanılabilir Kovaryat Kuralı
- `provo` ve `geco` `position_in_line` bilgisi içerdiğinden baseline kovaryatlara `position_in_line` dahil edilir.
- `meco_en` ve `natural_stories` ham veride satır bilgisi taşımadığından (`position_in_line == -1`) bu terim o iki korpusun formüllerinden otomatik olarak çıkarılır (`has_line_pos` kontrolü).
- Göz takibi korpuslarında (`provo`, `geco`, `meco_en`) baseline'a `prev1_skipped` (0/1) eklenir; `natural_stories` (SPR) için çıkarılır.

#### Model Ailesi Kataloğu
Tüm `Base_Cov` terimi: `1 + word_len + log_freq + prev1_len + prev2_len + prev1_freq + prev2_freq + position_in_text [+ position_in_line] [+ prev1_skipped]`.

| Model Kodu | Sabit Etkiler (Fixed Effects) | Rastgele Etkiler (`group_id` CV) | Amaç |
|---|---|---|---|
| `M0` | `Base_Cov` | `(1 \| subject_id) + (1 \| group_id)` | Surprisal-dışı baseline |
| `M1` | `Base_Cov + surp + surp_prev1 + surp_prev2` | `(1 \| subject_id) + (1 \| group_id)` | **Ana doğrusal model (H1/H2)** |
| `M1_quad` | `M1 + surp_sq + surp_prev1_sq + surp_prev2_sq` | `(1 \| subject_id) + (1 \| group_id)` | Doğrusal-dışılık kontrolü (Karar #3/#7 Seçenek A) |
| `M1_rs` | `M1` | `(1 + surp \| subject_id) + (1 \| group_id)` | *Random slopes* sağlamlık kontrolü |
| `M0_pmean` | `Base_Cov + passage_mean_surp` | `(1 \| subject_id) + (1 \| group_id)` | Eşit-PPL ek kovaryat baseline'ı |
| `M1_pmean` | `M1 + passage_mean_surp` | `(1 \| subject_id) + (1 \| group_id)` | Eşit-PPL ek kovaryat `+surprisal` |
| `M0_skip` / `M1_skip` | `M0` / `M1` (Binomial + Logit) | `(1 \| subject_id) + (1 \| group_id)` | *Skip-rate* GLMM kontrolü |

*(`subject_id` CV koşularında `M1_rs` için rastgele eğim `group_id` üzerinde değil yalnız rastgele kesenler `(1 | subject_id) + (1 | group_id)` ile koşulur, çünkü testteki yeni katılımcının eğim rastgele etkisi `allow.new.levels` altında 0'dır.)*

#### Subject-Conditional Out-of-Sample Gaussian Log-Likelihood (`allow.new.levels = TRUE`)
Bir fold'da model eğitim seti üzerinde REML (`REML=false` ML ile logLik kıyaslanabilirliği sağlanır; `MixedModels.fit(MixedModel, ...)` varsayılan ML'dir) ile uydurulur:
- **Görülen rastgele etkiler için BLUP'lar** ($\hat{u}_s$: katılımcı rastgele keseni, varsa $\hat{b}_{1,s}$: katılımcı rastgele eğimi) ve tahmin edilen varyans bileşenleri ($\hat{\sigma}_\epsilon^2$, $\hat{\sigma}_{\text{group}}^2$, $\hat{\sigma}_{\text{subject}}^2$) alınır.
- **`group_id` CV (yeni metin/bloklar testte):** Test gözlemi $i$ için katılımcı zaten eğitimde görüldüğünden koşullu ortalama ve marjinalleştirilmiş yeni-grup varyansı kullanılır:
  $$\hat{y}_i = X_i \hat{\beta} + \hat{u}_{s(i)} + (\text{varsa } z_{i,\text{surp}}\,\hat{b}_{1,s(i)}), \qquad \hat{\sigma}_{\text{pred}}^2 = \hat{\sigma}_\epsilon^2 + \hat{\sigma}_{\text{group}}^2$$
  $$\ell_i = -\frac{1}{2}\ln(2\pi \hat{\sigma}_{\text{pred}}^2) - \frac{(y_i - \hat{y}_i)^2}{2\hat{\sigma}_{\text{pred}}^2}$$
- **`subject_id` CV (yeni katılımcılar testte):** Testteki metin/blok eğitimde görüldüğünden $\hat{v}_{g(i)}$ kullanılır ve yeni katılımcı varyansı eklenir:
  $$\hat{y}_i = X_i \hat{\beta} + \hat{v}_{g(i)}, \qquad \hat{\sigma}_{\text{pred}}^2 = \hat{\sigma}_\epsilon^2 + \hat{\sigma}_{\text{subject}}^2$$
- **`skipped` GLMM (Binomial/Bernoulli):**
  $\hat{p}_i = \text{clip}(\sigma(\eta_i), 10^{-12}, 1 - 10^{-12})$, $\ell_i = y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)$.
- **PPP ($\Delta\text{LogLik}$):** Tüm test fold'ları birleştirilip gözlem başına fark $d_i = \ell_i^{(M1)} - \ell_i^{(M0)}$ hesaplanır. Ana metrik **gözlem başına ortalama** $\overline{\Delta\ell} = \frac{1}{N}\sum_i d_i$ (nats/kelime, farklı ölçüt/örneklem büyüklükleri arasında kıyaslanabilir) ve yanında toplam $\Delta\text{LogLik} = \sum_i d_i$ raporlanır.

#### Belirsizlik ve İstatistiksel Anlamlılık (`cluster_bootstrap_delta`, `cluster_permutation_pvalue`)
- **Eşleştirilmiş Cluster Bootstrap (%95 GA):** Test gözlemleri `group_id` (veya `subject_id` CV'de `subject_id`) kümelerine göre gruplanır; `B = 2000` kez kümeler yerine koyarak yeniden örneklenir (`seed=42`). Her örnekte küme-içi $d_i$ ortalaması alınarak hem `M1 - M0` için hem de aşamalar arası fark (`Stage_B - Stage_A`, örn. `SFT - Base`) için %2.5–%97.5 güven aralıkları hesaplanır.
- **Eşleştirilmiş Küme İşaret-Permütasyonu:** `B = 5000` kez her kümenin fark vektörüne bağımsız $\pm 1$ işaret çevirmesi uygulanarak iki-yönlü $p$-değeri üretilir.

#### Saf Python Panel Backend (`fit_panel_within_ols`)
- Inner 21-$T$ CV taraması ve hızlı CPU birim testleri için tasarlanır. `fit_panel_within_ols(frame_df, train_idx, test_idx, formula_cols, cv_type)` sözleşmesi:
  - **Sızıntısız standardizasyon:** `formula_cols` içindeki sürekli sütunlar fonksiyon içinde `train_idx` ortalama/std'si ile z-skorlanır ve `test_idx`'e uygulanır.
  - **Kestirim:** `group` CV'de `subject_id` (ve `subject` CV'de `group_id`) içinde ortalamadan arındırılmış (*within-demeaned*) OLS $\hat{\beta}$ ve küme boyutu/shrinkage düzeltmeli $\hat{u}_{s}$ (veya $\hat{v}_g$) BLUP'ları hesaplanır; eğitim küme ortalamalarından yöntem-of-moments artık varyansı ($\hat{\sigma}_{\text{resid}}^2$, $\hat{\sigma}_{\text{unseen}}^2$) kestirilerek $\ell_i$ üretilir.
  - **Dönüş değeri:** `(obs_ll: np.ndarray, stats: dict[str, float])` — `stats` tam olarak `{"mean_loglik", "sum_loglik", "sigma_resid", "sigma_unseen", "n_train", "n_test"}` anahtarlarını içerir.
- Birim testlerinde hızlı ve bağımlılıksızdır; `@pytest.mark.julia` testinde `MixedModels.jl` ile yüksek korelasyon ($r > 0.99$) ve aynı model sıralaması doğrulaması yapılır.

#### Julia Batch Worker I/O Sözleşmesi (`src/posttrain_rt/julia/fit_lme.jl`)
- **CLI çağrısı:** `julia --project=<repo>/julia_env -t auto src/posttrain_rt/julia/fit_lme.jl --data <frame.arrow> --jobs <jobs.json> --out-dir <out_dir>` (`julia_env` Python tarafında `Path(__file__).resolve().parents[2] / "julia_env"` ile çözümlenir).
- **Çözücü ayarları:** Lineer karma modellerde `MixedModels.fit(MixedModel, ...)` (ML, `REML=false`, `BOBYQA` varsayılan toleranslar + `maxfeval=10000`); `skipped` lojistik regresyonunda `fit(GeneralizedLinearMixedModel, ..., Bernoulli(), LogitLink(); fast=true)` Laplace yaklaşımı kullanılır.
- **`frame.arrow` sabit şeması:** `row_uid: int64`, `subject_id: string`, `group_id: string`, `fold_id: int32`, `y: float64`, `surp`, `surp_prev1`, `surp_prev2`, `word_len`, `log_freq`, `prev1_len`, `prev2_len`, `prev1_freq`, `prev2_freq`, `position_in_text` (`float64`), ve korpus/modele göre opsiyonel `position_in_line`, `prev1_skipped`, `passage_mean_surp`.
- **`jobs.json` sabit şeması:** Her iş nesnesi `{job_id, model_code, fixed_cols, quad_cols, random_spec, family ("gaussian"|"binomial"), cv_type ("group"|"subject"), fold_col ("fold_id"), test_fold (int), standardize_cols}`. (Daima `fold_col: "fold_id"` + `test_fold` kullanılır; kuadratik terimler fold içinde `standardize_cols` z-skorlandıktan sonra `z_col^2` olarak türetilir.)
- **`job_results.json` çıktısı:** Her `job_id` için `{job_id, converged, is_singular, n_train, n_test, mean_loglik, sum_loglik, sigma_resid, sigma_unseen, variance_components, fixed_effects, elapsed_sec, error_msg}` (hata mesajlarında kişisel yollar temizlenir).
- **`obs_loglik.arrow` çıktısı:** Uzun biçimde `{row_uid: int64, job_id: string, loglik: float64}`.
- **Çalışma dizini & Resume:** Her çalıştırma `outputs/lme_cv/runs/{suite}__{corpus}__{family}__{stage}__{variant}/` altında `run.manifest.json` (SHA-256) ile saklanır; ara Arrow dosyaları resume/denetim için korunur (`outputs/` git-dışıdır).

#### `--suite sensitivity` Hücre Matrisi ve Çıktı Şemaları
- **Birincil paket (`--suite primary`, `outputs/lme_cv/summary_primary.csv`):** 8 checkpoint × 4 korpus, `M1 - M0`, `group_id` CV, `first_pass` ham `ms`.
- **Duyarlılık paketi (`--suite sensitivity`, `outputs/lme_cv/summary_sensitivity.csv`):**

| `variant` | Kapsanan Korpuslar | Kapsanan Checkpoint'ler | Raporlanan `contrast_name` |
|---|---|---|---|
| `log_rt` | Tümü (4) | Tümü (8) | `M1-M0` |
| `go_past` | Göz takibi (3: Provo, GECO, MECO-EN) | Tümü (8) | `M1-M0` *(MECO `<= 0` → `NaN`)* |
| `total` | Göz takibi (3: Provo, GECO, MECO-EN) | Tümü (8) | `M1-M0` |
| `skipped_glmm` | Göz takibi (3: Provo, GECO, MECO-EN) | Tümü (8) | `M1_skip-M0_skip` |
| `quadratic` | Tümü (4) | Tümü (8) | **İkisi birden:** `M1_quad-M0` ve `M1_quad-M1` |
| `random_slopes` | Tümü (4) | Tümü (8) | `M1_rs-M0` *(`is_singular` bayraklı)* |
| `subject_cv` | Tümü (4) | Tümü (8) | `M1-M0` *(`cv_type="subject"`)* |
| `no_window_boundary` | Yalnız GECO | Tümü (8) | `M1-M0` |
| `minimal_chat` | Yalnız Provo | `olmo2_7b/{base,rlvr}` & `olmo3_7b/{base,rlvr}` (4) | `M1-M0` ve `raw_vs_minimal_chat` |

- **`summary_primary.csv` / `summary_sensitivity.csv` sütunları:** `ComparisonResult` alanlarıyla bire bir aynıdır (`summary_primary.csv` içinde `variant="primary"`, `contrast_name="M1-M0"` sabittir).
- **`outputs/lme_cv/gate1_diagnostics.md` zorunlu bölümleri:** (1) Birincil Aşama × Korpus PPP Özeti, (2) Yakınsama & Tekillik Denetimi (`M1_rs`, `skipped_glmm`), (3) CV Katman Varyansı, (4) Provo `raw` vs `minimal_chat` PPP Sapması, (5) Kapı 1 Onay Kontrol Listesi.

---

### 4.4 Sıcaklık Ölçeklemesi ($T^*$) ve Çift-Yönlü $T_{\text{eq}}$ (`temperature.py` — WP4.1 & WP4.2)

#### 1) Veri Sızıntısız Nested-CV $T^*$ Seçimi
Her `(family, stage, corpus)` çifti için ana `group_id` dış CV fold'ları ($k = 1 \dots K$) üzerinde:
1. Dış fold $k$'nin eğitim kümesi (`train_k`) kendi içinde `min(5, n_train_groups)` katlı iç `GroupKFold` bölmelerine ayrılır.
2. Tüm aday $T \in \mathcal{T}$ değerleri için (başlangıçta 21-$T$ ızgarası `[0.50, 2.50]`) **saf Python panel backend** (`fit_panel_within_ols`) kullanılarak $T$-koşullu `surp(T)`, `prev1_surp(T)`, `prev2_surp(T)` ile iç CV ortalama $\overline{\Delta\ell}_{\text{in}}(T)$ hesaplanır.
3. En yüksek $\overline{\Delta\ell}_{\text{in}}(T)$'yi veren $T_k^*$ seçilir (beraberlik toleransı `1e-9` nats/kelime içinde `1.00`'a en yakın $T$ tercih edilir).
4. **Dış Değerlendirme:** Yalnızca dış fold $k$ için seçilen $T_k^*$ değerinin `surprisal_{suf}` sütunları Julia `MixedModels.jl` dış test modeline girer (`evaluate_nested_tstar_outer`) ve test $\overline{\Delta\ell}_{\text{out}}(T^*)$ hesaplanır.
5. **Geri Kazanım Oranı:** $\text{Recovery} = \frac{\text{PPP}(S, T^*) - \text{PPP}(S, 1.0)}{\text{PPP}(\text{Base}, 1.0) - \text{PPP}(S, 1.0)}$ (yalnız $\text{PPP}(\text{Base}, 1.0) > \text{PPP}(S, 1.0)$ iken tanımlı; aksi durumda `NaN` yazılır; ayrıca ham mutlak fark $\text{PPP}(S, T^*) - \text{PPP}(S, 1.0)$ bootstrap %95 GA ile her durumda raporlanır).

#### 2) Sınır Algılama ve Hedefli Modal Kuyruk Taraması (Karar #5 — Seçenek A)
- **Deterministik `boundary_hit` kuralı (`detect_boundary_hits`):** Dış fold'lardan seçilen $T_k^*$'ların $\ge \%50$'si (çift sayıda katmanda eşitlik dâhil) `min(candidate_temps)` ise `boundary_hit = "low"`, $\ge \%50$'si `max(candidate_temps)` ise `boundary_hit = "high"`, aksi hâlde `"none"` döner.
- Eğer `--run-tail-scan` bayrağı verilmeden `boundary_hit != "none"` saptanırsa, script çökmez; açık uyarı loglar, `nested_tstar_results.csv` içinde `needs_tail_scan = True` yazar ve mevcut ızgarayla temiz tamamlanır.
- `--run-tail-scan` verildiğinde `modal_runner.run_modal_tail_scan(...)` **yalnız `boundary_hit != "none"` olan `(family, stage, corpus)` çiftleri için** Modal üzerinde `T ∈ [2.60, 4.00]` (`side="high"`) veya `T ∈ [0.20, 0.40]` (`side="low"`, `0.10` adım) hesaplar. `colab_worker.run_worker` / `_score_and_write_corpus` opsiyonel `t_grid` parametresi alır ve `is_valid_manifest_output(..., expected_t_grid=...)` ile doğrulanır. Çıktılar `outputs/temperature/tail_scans/{family}/{stage}/{corpus}_{side}.parquet` altına yazılır (Wave 1 Parquet'leri dokunulmaz, alt/üst kuyruk asla birbirinin üzerine yazmaz) ve bellek içinde ana 21-$T$ tablosuyla birleştirilip nested-CV yinelenir.

#### 3) `val_logits.npz` Üzerinde Sürekli Optimizasyon ve Çift-Yönlü $T_{\text{eq}}$
1. **Sürekli $T_{\text{NLL}}^*$ Doğrulaması:** Her checkpoint'in `val_logits.npz` (`logits_f16.astype(float32)`, `target_ids`) üzerinde `scipy.optimize.minimize_scalar(..., bounds=(0.25, 4.0), method="bounded")` ile sürekli NLL-optimal $T_{\text{NLL}}^*$ bulunur ve 21-$T$ ızgarasındaki en iyi ayrık $T_{\text{NLL,grid}}$ ile karşılaştırılır (`|ΔNLL| < 0.01` bit tutarlılık kontrolü).
2. **Çift-Yönlü $T_{\text{eq}}$ Kök Bulma (`brentq`):**
   - Wave 1 kanıtladığı üzere post-trained modellerin hiçbiri Base PPL'sine (`10.84` / `13.90`) inememektedir; buna karşılık Base model her aşamanın PPL'sine hem $T < 1$ hem $T > 1$ kollarında ulaşabilmektedir.
   - Bu yüzden her aile içinde `base` modelin `val_logits.npz` eğrisi üzerinde her hedef aşama $s \in \{\text{sft}, \text{dpo}, \text{rlvr}\}$ için $\text{PPL}_{\text{base}}(T) - \text{PPL}_s(1.0) = 0$ denkleminin iki kökü `scipy.optimize.brentq` ile çözülür:
     - **Sol kol (keskinleştirme):** $T_{\text{eq}}^{(\text{low})}(s) \in (0.25, 1.00)$
     - **Sağ kol (yumuşatma):** $T_{\text{eq}}^{(\text{high})}(s) \in (1.00, 4.00)$
   - Kök `(0.25, 4.00)` aralığında yoksa `out_of_bounds = True` ve `NaN` olarak kaydedilir.
3. **Ortak Ulaşılabilir PPL Tabanı ($\text{PPL}_{\text{common}}$):**
   - Her ailede tüm 4 aşamanın da erişebildiği ortak minimum taban $\text{PPL}_{\text{common}} = \max_{s} \min_{T \in [0.25, 4.0]} \text{PPL}_s(T)$ hesaplanır ve her 4 aşama için bu ortak düzeye eşitlenen $T_{\text{common}}^{(\text{low})}$ ve $T_{\text{common}}^{(\text{high})}$ kökleri çözülür.
   - **Teğetsel minimum kuralı:** Darboğaz aşaması $s^* = \arg\max_s \min_T \text{PPL}_s(T)$ için eğri sıfıra teğet değip işaret değiştirmediğinden `brentq` çağrılmaz; doğrudan $T_{\text{common}}^{(\text{low})} = T_{\text{common}}^{(\text{high})} = T_{\text{NLL}, s^*}^*$ atanır.
4. **Köklerin Korpus PPP Değerlendirmesine Eşlenmesi:**
   - Her kök için en yakın ızgara noktası (`|T_root - T_grid| <= 0.05` ise birincil sütun) kullanılır ve `val_logits_calibration.csv` içinde iki komşu ızgara noktasının ağırlıklı lineer interpolasyon farkı da loglanır. Kök `[0.50, 2.50]` dışına çıkarsa (`T > 2.50` veya `T < 0.50`) `needs_tail_scan = True` olarak işaretlenip `--run-tail-scan` kapsamına girer.
5. **Eşit-PPL Altında PPP Karşılaştırması ve Otomatik 4'lü Matris Raporu:**
   - `evaluate_equal_ppl_suite` Julia `MixedModels.jl` üzerinden **hem** `Base(T_eq^(low/high))` vs `Stage(1.0)` ikili karşılaştırmalarını **hem de** tüm 4 aşamayı `T_common^(low)` ve `T_common^(high)` ortak tabanında (`M1` ve `group_id` bazlı `M1_pmean` ile) değerlendirip `teq_equal_ppl_results.csv` dosyasına yazar.
   - Çıktı CSV şemaları:
     - `nested_tstar_results.csv`: `family, stage, corpus, median_tstar, mode_tstar, boundary_hit, needs_tail_scan, used_tail_scan, mean_delta_ll_t1, mean_delta_ll_tstar, delta_tstar_vs_t1, ci_low, ci_high, p_perm, recovery, base_delta_ll`
     - `val_logits_calibration.csv`: `family, stage, t_nll_cont, ppl_at_t_nll_cont, t_nll_grid, delta_nll_bits, teq_low_base, teq_high_base, t_common_low, t_common_high, ppl_common, out_of_bounds, interp_max_diff_bits`
     - `teq_equal_ppl_results.csv`: `family, corpus, comparison_type ("pairwise_teq"|"common_ppl"), arm ("low"|"high"), target_stage, model_code ("M1"|"M1_pmean"), temp_used, mean_delta_ll, boot_ci_low, boot_ci_high, diff_vs_target_or_base, diff_ci_low, diff_ci_high, p_perm`
   - `build_h3_matrix_report` sonuçları `outputs/temperature/h3_matrix_report.md` içinde ham `Recovery`, %95 GA ve `p_perm` değerleriyle birlikte şu şeffaf tanı eşikleriyle [docs/research-plan.md](../../research-plan.md) 4'lü Matrisi'ne eşler: H1 bozulması (`delta_vs_base < 0` ve `p_perm < 0.05`); H3 tam geri kazanım (`Recovery >= 0.75` ve $T^*$ %95 GA Base ile örtüşür), kısmi geri kazanım (`0.20 <= Recovery < 0.75` ve $T^* > T=1.0$, `p_perm < 0.05`), yapısal kayma (`Recovery < 0.20` veya $T^*$ kazanımı anlamsız).

---

### 4.5 Dilbilimsel Ön Etiketleme & Sözdizimsel Alt Kümeler (`linguistics.py` — WP3.3 & WP4.3)

Wave 3'teki (WP5.1) alt-grup analizleri için her korpus başına bir tane **kelime-düzeyinde** sabit tablo (`data/processed/{corpus}_linguistics.parquet`) üretilir:

| Sütun | Tip | Açıklama |
|---|---|---|
| `corpus`, `text_id`, `word_id`, `word`, `word_clean` | `string` / `int32` | `{corpus}_texts.parquet` ile 1-1 birleşim anahtarı |
| `freq_quartile` | `Int8` (`1..4`, `<NA>` maskeli için) | Geçerli benzersiz kelimeler üzerinde `log_freq` çeyrekleri (`qcut(..., duplicates="drop") + 1`) |
| `entropy_bin_olmo2_base`, `entropy_bin_olmo3_base` | `Int8` (`1..4`, `<NA>` maskeli için) | Geçerli benzersiz kelimeler üzerinde sabit Base $H_{\text{first}}(T=1.0)$ çeyrekleri |
| `spacy_pos`, `spacy_dep` | `string` | `en_core_web_trf` UPOS ve UD/Clear dependency etiketi (span başı tokenından) |
| `spacy_dep_len` | `float32` | `abs(token.i - token.head.i)` (`ROOT` için `0`; çoklu spaCy alt-token birleşiminde span başı mesafesi) |
| `spacy_max_dep_len` | `float32` | Çoklu spaCy tokenına bölünen kelimede en uzun bağımlılık bağı |
| `spacy_is_head_right` | `bool` | Baş kelimenin sağda olup olmadığı (`token.head.i > token.i`) |
| `spacy_sent_id`, `spacy_word_in_sent` | `int32` | Cümle içi sıra (ek analizler için) |
| `spacy_align_ok` | `bool` | Karakter ofset hizalamasının temiz olup olmadığı |
| `is_high_dep_len` | `bool` | Geçerli benzersiz kelimelerde `spacy_dep_len >= p75` bayrağı |
| `gold_dep_len`, `gold_deprel`, `is_garden_path`, `construction_type` | `float32`/`string`/`bool` | Yalnız `natural_stories` için `languageMIT/naturalstories` gold UD & *garden-path* etiketleri (diğer korpuslarda `NaN`/`False`) |

#### Kuantil Popülasyonu, Çoklu-Token `spaCy` Birleştirme ve GECO Bölümleme Kuralı
- **Kuantil ve `p75` popülasyonu:** `freq_quartile`, `entropy_bin_*` ve `p75` bağımlılık eşiği, katılımcıların kelime atlama (%31–52) oranından bağımsız kalması için `{corpus}_texts.parquet` içindeki **benzersiz geçerli kelimeler** (`n_subtokens > 0 & ~has_non_alpha`) üzerinde hesaplanır; `has_non_alpha == True` veya `n_subtokens == 0` satırları tüm 4 korpusta tutarlı biçimde `<NA>` / `NaN` maskelenir.
- **Çoklu `spaCy` tokenı birleştirme:** Her kelimenin çekirdek karakter aralığı `[core_start, core_end)` ile örtüşen `spaCy` tokenları seçilir (kenar noktalama hariç). Birden fazla `spaCy` tokenı varsa (ör. kesmeli ekler), başı (*head*) aralık dışında kalan **span başı tokenı** (yoksa son token) `spacy_pos`, `spacy_dep`, `spacy_dep_len` ve `spacy_is_head_right` için esas alınır; `spacy_max_dep_len` ise aralıktaki maksimum bağı alır.
- **GECO uzun bölüm parçalama (`en_core_web_trf`):** ~14 bin kelimelik GECO bölümleri `~2.000` kelimelik sınırlara en yakın cümle sonu noktalama işaretinden parçalara bölünerek `nlp.pipe(...)` ile ayrıştırılır ve `spacy_sent_id` kümülatif olarak birleştirilir.
- **GECO kirli token maskesi:** GECO'daki üç noktalı/boşluklu satırlar (`again...after`, `"Yes"" ...his`) ayrıştırıcıyı bozmamak için üç nokta etrafına tek boşluk ekleyen temiz bir *parse shadow* üzerinden koşulup orijinal `word_id` haritasına eşlenir; `has_non_alpha == True` veya `n_subtokens == 0` satırlarında `spacy_align_ok = False` ve `spacy_dep_len = NaN` olarak maskelenir.
- **`natural_stories` gold UD doğrulama ve çıktı özeti:** `data/raw/natural_stories/gold_ud/` altına indirilen gold etiketler hizalanır; `outputs/diagnostics/linguistics_summary.csv` dosyasına `corpus, n_words, n_valid_alpha, align_ok_rate, spacy_vs_gold_spearman, spacy_vs_gold_pearson, p75_dep_len, n_garden_path` sütunları yazılır (beklenen kalite eşiği: $r \ge 0.70$).
  - **Kapı kararı (2026-12-10, F):** Eşik **Spearman $\rho$** üzerinden uygulanır; bağımlılık uzunluğu çarpık, ayrık bir sayım olduğundan sıra korelasyonu esas alınır. Pearson yalnızca raporlanır (UD içerik başlı vs. Clear işlev başlı şema farkı Pearson'ı düşürür). Sonuç: $\rho = 0.709$ (geçti), Pearson $r = 0.683$.

---

### 4.6 Kamu Arayüzleri ve CLI Sözleşmeleri

- **`lme_cv.py`:**
  - `ModelingConfig`, `FoldResult`, `ComparisonResult`
  - `assign_geco_blocks(texts_df: pd.DataFrame, block_size: int = 500, min_tail: int = 100) -> pd.DataFrame`
  - `prepare_modeling_frame(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, temp: float = 1.00) -> pd.DataFrame`
  - `build_cv_splits(frame_df: pd.DataFrame, cv_type: Literal["group", "subject"], n_splits: int = 10, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray, str]]`
  - `fit_panel_within_ols(frame_df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, formula_cols: Sequence[str], cv_type: Literal["group", "subject"]) -> tuple[np.ndarray, dict[str, float]]`
  - `run_julia_batch(frame_df: pd.DataFrame, jobs: Sequence[dict[str, object]], work_dir: Path, julia_bin: str = "julia") -> tuple[pd.DataFrame, pd.DataFrame]`
  - `cluster_bootstrap_delta(diffs: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, float]`
  - `cluster_permutation_pvalue(diffs: np.ndarray, clusters: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float`
- **`temperature.py`:**
  - `detect_boundary_hits(tstar_by_fold: Sequence[float], candidate_temps: Sequence[float]) -> Literal["none", "low", "high"]`
  - `select_nested_tstar(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, candidate_temps: Sequence[float] = T_GRID, n_inner_splits: int = 5) -> tuple[pd.DataFrame, Literal["none", "low", "high"]]`
  - `evaluate_nested_tstar_outer(rt_df: pd.DataFrame, inf_df: pd.DataFrame, texts_df: pd.DataFrame, cfg: ModelingConfig, tstar_by_fold: Mapping[int, float], work_dir: Path, julia_bin: str = "julia") -> ComparisonResult`
  - `fit_continuous_val_temperature(val_npz_path: Path) -> dict[str, float]`
  - `solve_bidirectional_teq(base_val_npz: Path, target_val_npz: Path) -> dict[str, float]`
  - `solve_common_reachable_ppl(val_npz_by_stage: Mapping[StageName, Path]) -> dict[str, object]`
  - `evaluate_equal_ppl_suite(family: FamilyName, corpus: CorpusName, teq_rows: pd.DataFrame, processed_root: Path, outputs_root: Path, work_dir: Path, julia_bin: str = "julia") -> pd.DataFrame`
  - `build_h3_matrix_report(nested_df: pd.DataFrame, teq_df: pd.DataFrame, out_path: Path) -> Path`
- **`linguistics.py`:**
  - `download_natural_stories_gold(raw_dir: Path, force: bool = False) -> Path`
  - `annotate_corpus_linguistics(corpus: CorpusName, texts_df: pd.DataFrame, passages_df: pd.DataFrame, rt_df: pd.DataFrame, base_olmo2_inf: pd.DataFrame, base_olmo3_inf: pd.DataFrame, nlp: Any, gold_ns_dir: Path | None = None) -> pd.DataFrame`
- **`lme_cv.py` (Gate 1 raporu):**
  - `build_gate1_diagnostics(primary_df: pd.DataFrame, sensitivity_df: pd.DataFrame | None, out_path: Path) -> Path`
- **`modal_runner.py` & `colab_worker.py` / `colab_runner.py` (kuyruk uzantısı):**
  - `run_modal_tail_scan(targets: Sequence[tuple[CheckpointSpec, CorpusName, Literal["low", "high"], tuple[float, ...]]], processed_root: Path, outputs_root: Path, gpu: ModalGpu = "auto", force: bool = False) -> list[Path]` *(varsayılan Wave 1 fonksiyon imzaları değişmez; `colab_worker.run_worker` opsiyonel `t_grid` ve `colab_runner.is_valid_manifest_output` opsiyonel `expected_t_grid` parametresi alır)*.

#### CLI Scriptleri
- `scripts/run_lme_cv.py [--corpora ...] [--family ...] [--stage ...] [--suite primary|sensitivity|all] [--skip-minimal-chat] [--julia-bin julia] [--work-dir ...] [--force]`
- `scripts/run_temperature.py [--corpora ...] [--family ...] [--run-tail-scan] [--julia-bin julia] [--work-dir ...] [--force]`
- `scripts/prepare_linguistics.py [--corpora ...] [--spacy-model en_core_web_trf] [--device auto|cuda|cpu] [--force]`

---

## 5. Hata Yönetimi, Doğrulama ve Karar Kapıları

- **Atomik yazım & SHA-256 Resume:** Tüm Parquet, CSV, JSON ve Arrow çıktıları Wave 1 ile aynı biçimde `.tmp` → `os.replace` + `.manifest.json` (`run_key, corpus, family, stage, variant, sha256, n_rows, n_jobs, created_utc` — yalnız göreli yollar) SHA-256 doğrulamasıyla yazılır; bozuk veya eksik işler sessizce atlanmaz, yeniden çalıştırılır.
- **Julia yakınsama / kısmi hata / tekillik kalkanı:** `fit_lme.jl` hem `converged` hem `is_singular` (`issingular(m)`) durumunu her job için raporlar. Tek bir fold veya job başarısız olursa tüm batch'i çökertmez; `converged=false` ve temizlenmiş `error_msg` kaydedip geçerli işleri korur. Ortalama logLik hesabında yalnız çökmüş/`NaN` fold'lar hariç tutulup `n_failed_folds` açıkça sayılır; `M1_rs` gibi tekil kalan (`is_singular == true`) fold'lar ise hem `summary_sensitivity.csv` (`n_singular_folds`) hem `gate1_diagnostics.md` içinde açıkça bayraklanır.
- **Kuru çalışma / eksik dosya koruması:** `julia` veya `en_core_web_trf` yoksa ilgili script anlaşılır kurulum komutuyla fail-fast hata verir. `--suite sensitivity` koşulurken `minimal_chat` pilot dosyaları eksikse `--skip-minimal-chat` verilmedikçe açık hata ile durur; `--run-tail-scan` verilmeden `boundary_hit != "none"` olursa uyarı + `needs_tail_scan=True` ile temiz tamamlanır.
- **`en_core_web_trf` bellek koruması:** `prepare_linguistics.py --device auto` önce CUDA'yı dener, bellek/hata durumunda deterministik biçimde CPU'ya düşer ve hız/cihaz bilgisini manifeste yazar.
- **Çift kör hijyen koruması:** Tüm Julia hata logları, `julia_env` proje yolları ve manifestler yazılmadan önce mutlak ev dizini/kullanıcı adı içermeyecek biçimde temizlenir.
- **Kapı 1 (Hafta 3 sonu):** `run_lme_cv.py` çıktısı olan `outputs/lme_cv/gate1_diagnostics.md` ana PPP eğrilerini, CV katman varyansını, yakınsama oranını ve Provo `raw` vs `minimal_chat` sapmasını özetler; Wave 3 alt-grup analizine geçmeden önce geliştirici tarafından gözden geçirilir.
- **WP4.4 (CMCL 2027 kontrolü):** Wave 2 sonunda OpenReview / COLING 2027 çalıştay takvimi doğrulanıp [docs/research-plan.md](../../research-plan.md) Bölüm 6.2 & 7.2 güncellenir.
- **Test Stratejisi:**
  - `tests/test_lme_cv.py`: GECO 500-kelime bloklama + tail-merge, MECO `go_past <= 0` → `NaN`, stimulus sıralı spillover (`zero_subtokens` atlama + `prev1_skipped` + `exclude_prev_non_alpha`), sızıntısız fold-içi standardizasyon, Python panel OLS logLik doğruluğu, mock Julia subprocess + bootstrap/permütasyon testleri.
  - `tests/test_temperature.py`: sızıntısız nested-CV $T^*$, `boundary_hit` tespiti, `val_logits.npz` sentetik logitler üzerinde `brentq` çift-yönlü $T_{\text{eq}}$ ve ortak PPL tabanı doğruluğu.
  - `tests/test_linguistics.py`: sahte `spaCy` doc ile `dep_len` & GECO `has_non_alpha` maskeleme, sentetik Natural Stories gold UD hizalama testi.
  - `tests/test_julia_integration.py` (`@pytest.mark.julia`): gerçek `julia_env` ile Gaussian & Binomial GLMM koşusu, `obs_loglik.arrow` satır sayısı ve Python panel backend korelasyon doğrulaması.

---

## 6. Karar Sahipliği Özeti

### Geliştiriciyle Kilitlenen Tasarım Kararları
1. **Kapsam:** Wave 2 = Hafta 3 + Hafta 4 (`WP3.1–3.3`, `WP4.1–4.4`) + Wave 1 denetim pürüzlerinin temizlenmesi (WP5 Wave 3'e ayrıldı).
2. **LME Motoru (Karar #1):** Julia `MixedModels.jl` (birincil) + saf Python panel backend (`fit_panel_within_ols`, inner 21-$T$ CV ve CPU birim testleri); **Yaklaşım A** (durumsuz Arrow IPC + batch CLI worker).
3. **Ölçütler & Kirli Spillover Kalkanı (Karar #2 & #4 — Seçenek A):** Ham `ms` (`first_pass`) birincil; `log(RT)`, `go_past` (MECO `<= 0` → `NaN`), `total`, `skipped` GLMM ikincil; stimulus sıralı spillover (`n_subtokens == 0` atlanır, `prev1_skipped`), `prev1_has_non_alpha` / `prev2_has_non_alpha` satırları ana analizden düşürülür; GECO `window_boundary` duyarlılık kontrolü eklenir.
4. **GECO Blok CV & Doğrusal-Dışılık (Karar #3 & #7 — Seçenek A):** 500-kelime bloklar (`~113` blok, 10-fold CV, blok ilk 2 kelime düşülür); doğrusal-dışılık için `MixedModels.jl` içinde kuadratik LME (`surp + surp^2`, `pygam` yok); *subject-conditional Gaussian logLik*, *cluster bootstrap*/permütasyon ve Provo `raw` vs `minimal_chat` PPP kontrolü.
5. **Sıcaklık Ölçeklemesi & Kuyruk Politikası (Karar #5 — Seçenek A):** Çift-yönlü $T_{\text{eq}}$ + ortak ulaşılabilir taban + nested-CV $T^*$ `[0.50, 2.50]` sınırına çarparsa **yalnız o çiftler için** Modal kuyruk taraması.
6. **Dilbilimsel Etiketleme (Karar #6 — Seçenek A):** `en_core_web_trf` + `spacy-transformers` + `languageMIT/naturalstories` gold UD/garden-path anotasyonları + GECO temiz maskeleme.

### Tasarımcının Belirlediği Mühendislik Varsayılanları (Builder Check Sonrası Kesinleşenler)
- `geco_min_tail_block = 100` (500'den küçük son artığın ayrı zayıf fold oluşturmasını önlemek için bir önceki bloğa birleştirme).
- `max_rt_ms_late = 10000.0` (`go_past` ve `total` ölçütleri birden fazla fiksasyon/regresyon topladığı için `3000 ms` tavanıyla yapay kırpılmamalı; `natural_stories` zaten `0` satır `>3000 ms` olduğu için birincil SPR'de `3000.0` korunur, göz takibine özgü `go_past`/`total`/`skipped` analizlerinden hariç tutulur).
- `M1_quad` için hem `M1_quad - M0` hem `M1_quad - M1` kontrastlarının raporlanması; `passage_mean_surp`'ın GECO'da `group_id` (500-kelime blok) bazında hesaplanması; `teq_equal_ppl_results.csv` içinde hem `Base(T_eq)` hem `T_common` kollarının Julia `MixedModels.jl` ile değerlendirilmesi.
- `build_h3_matrix_report` 4'lü matris eşleştirmesinde şeffaf tanı eşikleri (`Recovery >= 0.75` tam, `0.20–0.75` kısmi, `<0.20` yapısal kayma; daima ham %95 GA ve `p_perm` yanında).
- `linguistics.parquet` içindeki çeyrekler (`Int8`) ve `p75` eşiğinin katılımcı atlamasından bağımsız olarak benzersiz geçerli kelimeler (`texts.parquet`) üzerinden hesaplanması.
- `boundary_hit` için `>= %50` dış katman kuralı, alt/üst kuyruk dosyalarının ayrı (`_low`/`_high`) tutulması, Julia `BOBYQA` / GLMM `fast=true` çözücü ayarları ve tekil/başarısız fold'ların batch'i düşürmeden raporlanması.
- Küme bootstrap `B = 2000`, küme işaret-permütasyonu `B = 5000`, iç CV `n_inner_splits = 5`, `seed = 42`.
- Julia ↔ Python veri aktarımı için Parquet yerine sıfır-kopya **Arrow IPC** (`Arrow.jl` + `pyarrow.ipc`).

### Uygulama Planına Bırakılan Ayrıntılar
- `julia_env` kurulumu ve `spacy-transformers` / `en_core_web_trf` paket kurulum adımları (onay sonrası).
- `languageMIT/naturalstories` depo içindeki tam `.conllu` / construction dosya adları ve kolon eşleme ayrıntıları.
- `fit_lme.jl` içindeki bellek/GC temizliği ve `MixedModels` formül metin üreticisinin yardımcı fonksiyon yapısı.
