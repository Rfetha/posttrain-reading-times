# F1 Faz 1 + Faz 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the end-to-end Faz 1 + Faz 2 (WP1.1–WP2.3) data normalization, token alignment, stateless Google Colab L4/A100 `bf16` inference (8 checkpoints × 4 corpora, 21-$T$ grid, $H(P)$, ~2,000-token validation logits), pilot reporting, and PPL/entropy diagnostics pipeline.

**Architecture:** All corpus loaders, Kiegeland (ACL 2026) token alignment, unit tests, and diagnostics run locally under `/home/ersoy/code/global_venv` over Parquet files in `data/` and `outputs/`. GPU inference runs statelessly on Google Colab L4/A100 VMs via `/home/ersoy/code/global_venv/bin/colab`, uploading only compact unique-text Parquets, executing `bf16` forward passes with `float32` `log_softmax` in bits, downloading each `(checkpoint, corpus)` Parquet immediately with SHA-256 atomic manifests, purging VM HF cache between checkpoints, and guaranteeing `colab stop` on exit or signal.

**Tech Stack:** Python 3.12 (`/home/ersoy/code/global_venv`), PyTorch `2.10.0+cu130`, Transformers `5.10.2` (`olmo2` + `olmo3`), Pandas, PyArrow, NumPy, `wordfreq`, `openpyxl`, `rdata`, `matplotlib`, `google-colab-cli` (`0.8.1`), `pytest`, `ruff`, `mypy`.

**Spec:** [docs/superpowers/specs/2026-12-09-f1-faz1-2-design.md](../specs/2026-12-09-f1-faz1-2-design.md)

---

## Global Constraints

- Python environment: `/home/ersoy/code/global_venv` (do NOT create a new `.venv`). Approved additions for this phase: `matplotlib`, `openpyxl`, `rdata` only.
- Quality gates on every task: `/home/ersoy/code/global_venv/bin/pytest`, `/home/ersoy/code/global_venv/bin/ruff check .`, `/home/ersoy/code/global_venv/bin/mypy`.
- Primary GPU: Google Colab via `/home/ersoy/code/global_venv/bin/colab` (L4 24 GB primary, A100 40–80 GB optional). Always `colab stop` on completion or error.
- Unquantized `torch.bfloat16` weights only (4-bit/8-bit quantization forbidden). `log_softmax` and entropy $H(P) = -\sum_v p_v \log_2 p_v$ always computed in `float32` in **bits** ($\log_2$).
- Uniform BOS token ID `100257` (`<|endoftext|>`) explicitly prepended in `raw` mode across all 8 checkpoints (including `allenai/Olmo-3-1025-7B` where `bos_token_id=None`).
- Sliding window: `max_len=2048, stride=512`, reset at each `text_id`, scoring non-overlapping tokens strictly once.
- Temperature grid: 21 values `T_GRID = (0.50, 0.60, ..., 2.50)`.
- Double-blind hygiene: no absolute user paths (`/home/ersoy/...`), author names, institutions, or usernames in any output JSON/CSV/Markdown/PNG.
- Git discipline: never commit `data/`, `outputs/`, or unrelated dirty working-tree docs; stage only task files per commit.

## Review Focus

1. **`Olmo-3-1025-7B` `bos_token_id=None` and Olmo-3 ChatML default `<functions></functions>` prompt injection:** `raw` must still prepend `100257`, and `minimal_chat` on Olmo-3 must suppress `<functions>` via an explicit minimal system message — pinned in Task 3 (`tests/test_token_align.py`).
2. **Standalone punctuation rows and BPE punctuation-merged tokens (`punctuation_merged=True`):** standalone punctuation must not get an artificial leading space in text reconstruction and must emit `NaN` surprisal/entropy (`n_subtokens == 0`), while letter+punctuation merged subtokens must be included in surprisal and flagged — pinned in Task 2 (`tests/test_corpora.py`), Task 3 (`tests/test_token_align.py`), and Task 4 (`tests/test_inference.py`).
3. **Validation `float16` logit precision and alignment round-trip:** `val_logits.npz` must verify `max(|log_softmax_f16_to_f32 - target_log_prob_f32|) < 2e-2` bits and reconstruct word-level surprisal via `(corpus_idx, text_id_idx, word_id)` — pinned in Task 4 (`tests/test_inference.py`).
4. **Colab preemption, `SIGINT`/`SIGTERM`, and corrupted local outputs on resume:** `ColabSession` must call `colab stop` even on exception or signal, and a Parquet with mismatched SHA-256 or row count must be re-run rather than silently skipped — pinned in Task 5 (`tests/test_colab_runner.py`).
5. **Colab L4 CUDA OOM during 21-$T$ chunking and VM disk exhaustion across sequential 14 GB checkpoints:** `score_corpus` must halve `chunk_size` (`256 → 128 → 64 → 32`) on OOM without quantizing, and `colab_worker.py` must purge `/root/.cache/huggingface/hub` after each checkpoint — pinned in Task 4 (`tests/test_inference.py`) and Task 5 (`tests/test_colab_runner.py`).

---

### Task 1: Dependencies & Core Config Registry (`config.py`)

**Files:**
- Modify: `pyproject.toml:11-21`
- Create: `src/posttrain_rt/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: none.
- Produces (`src/posttrain_rt/config.py`):
  - Type aliases: `FamilyName`, `StageName`, `CorpusName`, `PromptMode`, `RtMetricName`
  - Constants: `BOS_TOKEN_ID: int = 100257`, `MAX_LEN: int = 2048`, `STRIDE: int = 512`, `T_GRID: tuple[float, ...]` (21 values `0.50..2.50`), `CHECKPOINTS: tuple[CheckpointSpec, ...]` (8 specs), `OPEN_CORPORA: tuple[CorpusName, ...] = ("provo", "geco", "meco_en", "natural_stories")`
  - Dataclasses: `CheckpointSpec` (frozen), `CleaningConfig` (frozen)
  - Functions: `get_checkpoint(family: FamilyName, stage: StageName) -> CheckpointSpec`, `iter_checkpoints(family: FamilyName | None = None, stage: StageName | None = None) -> list[CheckpointSpec]`, `temp_col_suffix(temp: float) -> str` (e.g. `1.0 -> "t1_00"`, `0.5 -> "t0_50"`), `relpath_clean(path: Path, root: Path) -> str` (guarantees relative POSIX path for double-blind manifests).

- [x] **Step 1: Install approved packages into `/home/ersoy/code/global_venv` and update `pyproject.toml`**

Run:
```bash
/home/ersoy/code/global_venv/bin/pip install matplotlib openpyxl rdata
```
Expected: exit 0; `/home/ersoy/code/global_venv/bin/python -c "import matplotlib, openpyxl, rdata"` exits 0.
Add `"wordfreq"`, `"matplotlib"`, `"openpyxl"`, `"rdata"`, `"requests"` to `dependencies` in `pyproject.toml`.

- [x] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from pathlib import Path
import pytest
from posttrain_rt.config import (
    BOS_TOKEN_ID,
    CHECKPOINTS,
    MAX_LEN,
    STRIDE,
    T_GRID,
    CleaningConfig,
    get_checkpoint,
    iter_checkpoints,
    relpath_clean,
    temp_col_suffix,
)


def test_checkpoints_registry_matches_verified_hf_ids() -> None:
    assert len(CHECKPOINTS) == 8
    assert BOS_TOKEN_ID == 100257
    assert MAX_LEN == 2048
    assert STRIDE == 512
    assert get_checkpoint("olmo2_7b", "base").repo_id == "allenai/OLMo-2-1124-7B"
    assert get_checkpoint("olmo2_7b", "rlvr").repo_id == "allenai/OLMo-2-1124-7B-Instruct"
    assert get_checkpoint("olmo3_7b", "base").repo_id == "allenai/Olmo-3-1025-7B"
    assert get_checkpoint("olmo3_7b", "rlvr").repo_id == "allenai/Olmo-3-7B-Instruct"
    assert all(cp.bos_token_id == 100257 for cp in CHECKPOINTS)
    assert [cp.stage for cp in iter_checkpoints(family="olmo3_7b")] == ["base", "sft", "dpo", "rlvr"]


def test_t_grid_and_suffix_formatting() -> None:
    assert len(T_GRID) == 21
    assert T_GRID[0] == 0.50
    assert T_GRID[5] == 1.00
    assert T_GRID[-1] == 2.50
    assert temp_col_suffix(0.5) == "t0_50"
    assert temp_col_suffix(1.0) == "t1_00"
    assert temp_col_suffix(2.5) == "t2_50"


def test_cleaning_config_defaults_and_relpath_clean(tmp_path: Path) -> None:
    cfg = CleaningConfig()
    assert cfg.primary_rt_metric == "first_pass"
    assert cfg.exclude_skipped is True
    assert cfg.min_rt_ms == 50.0
    assert cfg.max_rt_ms == 3000.0
    nested = tmp_path / "outputs" / "x.parquet"
    assert relpath_clean(nested, tmp_path) == "outputs/x.parquet"
    with pytest.raises(ValueError):
        relpath_clean(Path("/etc/hosts"), tmp_path)
```

- [x] **Step 3: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.config'`.

- [x] **Step 4: Implement `src/posttrain_rt/config.py`**

Implement all types, frozen dataclasses, the 8 verified `CheckpointSpec` records from Spec Section 2 (including `chat_family`: `"none"` for base, `"tulu3"` for OLMo-2 post-trained, `"chatml"` for Olmo-3 post-trained), `CleaningConfig`, `get_checkpoint`, `iter_checkpoints`, `temp_col_suffix`, and `relpath_clean` (uses `path.resolve().relative_to(root.resolve()).as_posix()` and rejects paths outside `root`).

- [x] **Step 5: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_config.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/config.py tests/test_config.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 6: Commit**

```bash
git add pyproject.toml src/posttrain_rt/config.py tests/test_config.py
git commit -m "feat: add checkpoint registry, constants, and cleaning config"
```

---

### Task 2: Corpus Downloaders, Unified Schema & Validation Subset (`corpora.py` + `scripts/prepare_corpora.py`)

**Files:**
- Create: `src/posttrain_rt/corpora.py`
- Create: `scripts/prepare_corpora.py`
- Test: `tests/test_corpora.py`

**Interfaces:**
- Consumes: `posttrain_rt.config` (`CorpusName`, `CleaningConfig`, `OPEN_CORPORA`, `relpath_clean`).
- Produces (`src/posttrain_rt/corpora.py`):
  - `strip_edge_punct(word: str) -> tuple[str, int, int]` — returns `(word_clean_lower, rel_core_start, rel_core_end)` stripping leading/trailing Unicode `P*` characters while preserving word-internal apostrophes/hyphens (e.g., `"(don't)," -> ("don't", 1, 6)`).
  - `reconstruct_passage_offsets(words: Sequence[str]) -> tuple[str, list[tuple[int, int, int, int]]]` — builds `text_full` joining words with single space EXCEPT standalone Unicode `P*` rows (no artificial leading space); returns `(text_full, [(char_start, char_end, core_start, core_end), ...])` with strict invariant `text_full[char_start:char_end] == word`.
  - `finalize_corpus_tables(raw_rt: pd.DataFrame, corpus: CorpusName, modality: Literal["eye_tracking", "spr"], cfg: CleaningConfig = CleaningConfig()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` — computes `word_clean`, `word_len`, `log_freq` (`wordfreq.zipf_frequency(word_clean, "en")`), `is_oov_freq`, canonicalizes `skipped=True` RT columns to `NaN`, computes `is_line_initial`, `is_line_final`, `is_passage_initial_2`, `has_non_alpha`, `has_attached_punct`, and returns `(rt_df, texts_df, passages_df)` matching exact Spec Section 4.2 dtypes.
  - `apply_cleaning_filters(df: pd.DataFrame, cfg: CleaningConfig) -> pd.DataFrame` — sets `RT` from `cfg.primary_rt_metric` (for `spr` keeps `rt_total`), filters by active boolean flags and `[min_rt_ms, max_rt_ms]`.
  - `download_corpus(corpus: CorpusName, raw_dir: Path, force: bool = False) -> Path` — atomic `.part` download (deletes `.part` on failure) using official primary sources:
    - `provo`: OSF v2 API `https://api.osf.io/v2/nodes/sjefs/files/osfstorage/` (downloads `Provo_Corpus-Eyetracking_Data.csv`)
    - `geco`: `https://expsy.ugent.be/downloads/geco/` (`MonolingualReadingData.xlsx` + `EnglishMaterial.xlsx`)
    - `meco_en`: OSF v2 API `https://api.osf.io/v2/nodes/3527a/files/osfstorage/` (recursive discovery for `joint_data_trimmed.rda` or L1 trimmed `.rda`)
    - `natural_stories`: GitHub `https://raw.githubusercontent.com/languageMIT/naturalstories/master/naturalstories_RTS/processed_RTs.tsv` and `all_stories.tok`
  - Loaders: `load_provo(raw_dir: Path)`, `load_geco(raw_dir: Path)`, `load_meco_en(raw_dir: Path)`, `load_natural_stories(raw_dir: Path)`, `load_dundee(raw_dir: Path)` (returns `None` when `raw_dir` is missing/empty; raises clear `NotImplementedError` naming expected file layout if non-empty raw files arrive so parser can be plugged in).
  - `build_validation_subset(texts_by_corpus: Mapping[str, pd.DataFrame], passages_by_corpus: Mapping[str, pd.DataFrame], seed: int = 42, target_words_per_corpus: int = 380) -> tuple[pd.DataFrame, pd.DataFrame]` — selects contiguous passage prefixes starting at `word_id == 0` per corpus, returning `(val_texts_df, val_passages_df)`.
  - `prepare_all_corpora(raw_root: Path, processed_root: Path, diagnostics_root: Path, project_root: Path, corpora: Sequence[CorpusName] = OPEN_CORPORA, cfg: CleaningConfig = CleaningConfig(), download: bool = True, force: bool = False) -> dict[str, object]` — writes `{corpus}_{rt,texts,passages}.parquet`, `validation_subset.parquet`, `validation_passages.parquet`, `corpora_manifest.json`, and `corpora_summary.csv`.

- [x] **Step 1: Write the failing tests in `tests/test_corpora.py`**

Include tests verifying:
1. `test_strip_edge_punct_unicode_and_internal_marks`: `"(don't)," -> ("don't", 1, 6)`, `"“well-known”—" -> ("well-known", 1, 11)`, `"..." -> ("", 0, 0)`.
2. `test_reconstruct_passage_offsets_detached_punct`: `["Hello", ",", "world", "!"]` produces `"Hello, world!"` (no artificial space before `,` or `!`) and `text_full[cs:ce] == w` for every word.
3. `test_finalize_and_apply_cleaning_filters_canonical_skipped`: rows with `rt_first_pass == 0.0` or `NaN` get `skipped=True` and all RT columns canonicalized to `NaN`; `apply_cleaning_filters` drops `skipped`, `is_line_initial`, `is_line_final`, `is_passage_initial_2`, `has_non_alpha`, and out-of-range RT (`<50` or `>3000`); `is_oov_freq` is `True` for `"zxqvblorp"` and `False` for `"the"`.
4. `test_synthetic_loaders_provo_geco_meco_natural_stories_and_dundee_fallback`: construct tiny in-memory/temp CSV (Provo), `.xlsx` via `openpyxl` (GECO), synthetic `.rda`-mocked DataFrame (MECO-EN filtered to `lang == "en"`), TSV (Natural Stories with `modality == "spr"`), and empty `data/raw/dundee/` returning fallback `fourth_corpus_mode == "natural_stories_fallback"`.
5. `test_build_validation_subset_starts_at_word_zero_and_deterministic`: deterministic across two calls with `seed=42`, every `(corpus, text_id)` slice starts at `word_id == 0` and is contiguous `0..k-1`.
6. `test_download_corpus_cleans_part_file_on_network_error`: monkeypatch `requests.get` to raise `ConnectionError`; assert no `.part` file remains.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_corpora.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.corpora'`.

- [x] **Step 3: Implement `src/posttrain_rt/corpora.py` and `scripts/prepare_corpora.py`**

Implement the exact schemas from Spec Section 4.2, clean Unicode `P*` stripping (`unicodedata.category(ch).startswith("P")`), OSF v2 API recursive file lookup for Provo & MECO-EN, `openpyxl` reader for GECO, `rdata` reader for MECO-EN (`lang == "en"`), GitHub reader for Natural Stories, Dundee missing/empty fallback, deterministic validation subset builder, `corpora_manifest.json` (with relative paths via `relpath_clean`), `corpora_summary.csv`, and CLI `scripts/prepare_corpora.py [--corpora ...] [--rt-metric first_pass|go_past|total] [--no-download] [--force]`.

- [x] **Step 4: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_corpora.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/corpora.py scripts/prepare_corpora.py tests/test_corpora.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/corpora.py scripts/prepare_corpora.py tests/test_corpora.py
git commit -m "feat: add corpus downloaders, unified RT/text schema, and validation subset builder"
```

---

### Task 3: Prompt Prefix, Sliding Window & Kiegeland Token Alignment (`token_align.py`)

**Files:**
- Create: `src/posttrain_rt/token_align.py`
- Test: `tests/test_token_align.py`

**Interfaces:**
- Consumes: `posttrain_rt.config` (`BOS_TOKEN_ID`, `MAX_LEN`, `STRIDE`, `CheckpointSpec`, `PromptMode`).
- Produces (`src/posttrain_rt/token_align.py`):
  - `MINIMAL_CHAT_USER_PROMPT: str = "Continue reading the following text."`
  - `MINIMAL_CHAT_SYSTEM_PROMPT: str = "You are a helpful assistant."`
  - `@dataclass(frozen=True) class WindowSpec`: `start: int`, `end: int`, `score_from: int`
  - `@dataclass(frozen=True) class PassageAlignment`: `passage_token_ids: list[int]`, `word_subtoken_indices: list[list[int]]` (indices into `passage_token_ids` per word row), `punctuation_merged: list[bool]` (per word row).
  - `build_prompt_prefix(tokenizer: PreTrainedTokenizerBase, spec: CheckpointSpec, prompt_mode: PromptMode) -> list[int]`
  - `plan_sliding_windows(total_len: int, prefix_len: int, max_len: int = MAX_LEN, stride: int = STRIDE) -> list[WindowSpec]`
  - `align_passage_words(passage_text: str, words_df: pd.DataFrame, tokenizer: PreTrainedTokenizerBase) -> PassageAlignment`

- [x] **Step 1: Write the failing tests in `tests/test_token_align.py`**

Include tests verifying:
1. `test_plan_sliding_windows_exact_once_coverage`: for `passage_len` in `[1, 10, 2047, 2048, 2049, 4500]` and `prefix_len` in `[1, 25]`, assert every target index in `range(prefix_len, prefix_len + passage_len)` is covered **strictly once**, every window satisfies `end - start <= max_len`, `score_from >= start + 1`, and window 0 starts at `0` while windows `k >= 1` do not re-prepend prefix. Assert `ValueError` if `prefix_len >= max_len - stride`.
2. `test_align_passage_words_kiegeland_excludes_punct_and_flags_merged`: using a lightweight mock fast tokenizer returning explicit `input_ids` and `offset_mapping`, test `"Hello, world! ..."` where `","` and `"!"` are separate tokens (excluded from word indices, retained in `passage_token_ids`), `"..."` yields `word_subtoken_indices == []`, and a synthetic merged token covering `"world!"` overlaps `core_start..core_end` so it IS included and sets `punctuation_merged=True`.
3. `test_real_olmo2_and_olmo3_tokenizers_bos_and_chat_templates`: load cached HF tokenizers for `allenai/OLMo-2-1124-7B`, `allenai/OLMo-2-1124-7B-Instruct`, `allenai/Olmo-3-1025-7B`, and `allenai/Olmo-3-7B-Instruct`:
   - `raw` mode returns `[100257]` for ALL four (including `Olmo-3-1025-7B` where `tok.bos_token_id is None`).
   - `minimal_chat` on Base models still returns `[100257]`.
   - `minimal_chat` on `OLMo-2-1124-7B-Instruct` decodes with `<|user|>` and `<|assistant|>` and ends right before passage text.
   - `minimal_chat` on `Olmo-3-7B-Instruct` decodes with `<|im_start|>` and `<|im_end|>` and asserts `"<functions>" not in decoded`.
   - Real alignment on `"Hello, (don't) stop!"` excludes `,`, `(`, `)`, `!` from word subtoken lists while keeping `don't` subtokens.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_token_align.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.token_align'`.

- [x] **Step 3: Implement `src/posttrain_rt/token_align.py`**

Implement `build_prompt_prefix`, `plan_sliding_windows`, and `align_passage_words`. Use `tokenizer(passage_text, add_special_tokens=False, return_offsets_mapping=True)`. A subtoken with offset `(ts, te)` is assigned to word $i$ if `max(ts, core_start) < min(te, core_end)` (strict non-empty overlap with core word span); `punctuation_merged[i]` is `True` if any assigned subtoken extends outside `[core_start, core_end)` into a non-whitespace character (so leading space `Ġ` does NOT trigger `punctuation_merged`, while merged edge punctuation like `world.` DOES).

- [x] **Step 4: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_token_align.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/token_align.py tests/test_token_align.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/token_align.py tests/test_token_align.py
git commit -m "feat: add sliding window planner, prompt prefix builder, and Kiegeland token alignment"
```

---

### Task 4: Single-Pass `bf16`/`float32` Inference & Validation Logits (`inference.py`)

**Files:**
- Create: `src/posttrain_rt/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Consumes: `posttrain_rt.config` (`CheckpointSpec`, `PromptMode`, `T_GRID`, `MAX_LEN`, `STRIDE`, `temp_col_suffix`), `posttrain_rt.token_align` (`build_prompt_prefix`, `plan_sliding_windows`, `align_passage_words`).
- Produces (`src/posttrain_rt/inference.py`):
  - `load_model_and_tokenizer(spec: CheckpointSpec, device_map: str = "auto", dtype: torch.dtype = torch.bfloat16) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]` — loads unquantized `bf16` model in `eval()` mode; raises `ValueError` if quantization config is detected.
  - `compute_t_grid_metrics_from_logits(logits_f32: torch.Tensor, target_ids: torch.Tensor, t_grid: Sequence[float] = T_GRID, chunk_size: int = 256) -> tuple[np.ndarray, np.ndarray]` — returns `(surprisal_bits[N, len(T)], entropy_bits[N, len(T)])` in `float32`, with CUDA OOM recovery halving `chunk_size` down to `32` (`256 → 128 → 64 → 32`) before re-raising.
  - `score_corpus(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, spec: CheckpointSpec, texts_df: pd.DataFrame, passages_df: pd.DataFrame, prompt_mode: PromptMode, t_grid: Sequence[float] = T_GRID, chunk_size: int = 256, max_len: int = MAX_LEN, stride: int = STRIDE) -> pd.DataFrame` — returns exact Spec Section 4.2.3 schema (`corpus`, `text_id`, `word_id`, `word`, `n_subtokens`, `punctuation_merged`, `surprisal_t*`, `entropy_first_t*`, `entropy_mean_t*`, plus `window_boundary: bool` marking whether any subtoken of the word was scored at a sliding-window seam `score_from` for WP2.2 spike audit).
  - `extract_validation_logits(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, spec: CheckpointSpec, val_texts_df: pd.DataFrame, val_passages_df: pd.DataFrame, prompt_mode: PromptMode, max_len: int = MAX_LEN, stride: int = STRIDE) -> tuple[dict[str, np.ndarray], dict[str, object]]` — returns arrays (`logits_f16`, `target_ids`, `target_log_prob_f32`, `corpus_idx`, `text_id_idx`, `word_id`) and metadata dict (`corpus_names`, `text_ids`, `max_abs_err_bits`, `mean_abs_err_bits`, `n_val_tokens`).

- [x] **Step 1: Write the failing tests in `tests/test_inference.py`**

Include tests using a tiny random `Olmo2Config(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2)` CPU model and deterministic mock fast tokenizer:
1. `test_compute_t_grid_metrics_exact_bit_math_and_chunk_equivalence`: compare `compute_t_grid_metrics_from_logits` at `chunk_size=256` and `chunk_size=3` against manual `float32` `F.log_softmax(z / T, dim=-1) / math.log(2)` for `surprisal` and `entropy`; assert max diff `< 1e-5`.
2. `test_compute_t_grid_oom_halves_chunk_size`: monkeypatch first call to raise `torch.cuda.OutOfMemoryError` when `chunk_size > 64`; assert function succeeds at `chunk_size=64` and raises if OOM persists below `32`.
3. `test_score_corpus_schema_sliding_window_and_empty_subtokens`: run `score_corpus` with `max_len=16, stride=4` on a multi-window passage containing a standalone `"..."` word row; assert exact 70-column schema (key + `n_subtokens` + `punctuation_merged` + `window_boundary` + 3×21 float32 columns), `NaN` on `"..."`, and `surprisal_t1_00` finite & positive on real words.
4. `test_extract_validation_logits_precision_and_word_roundtrip`: run `extract_validation_logits`, reconstruct word surprisal at `T=1.0` from `logits_f16.astype(np.float32)` grouped by `(corpus_idx, text_id_idx, word_id)`, assert `meta["max_abs_err_bits"] < 2e-2` and reconstructed word surprisal matches `score_corpus` within `< 2e-2` bits.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_inference.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.inference'`.

- [x] **Step 3: Implement `src/posttrain_rt/inference.py`**

Implement `load_model_and_tokenizer`, `compute_t_grid_metrics_from_logits`, `score_corpus`, and `extract_validation_logits` strictly in `float32` for `log_softmax` and entropy in bits (`LN2 = math.log(2.0)`). Never accumulate full-vocab logits across a corpus — only inside `extract_validation_logits` for the ~2,000-token validation subset.

- [x] **Step 4: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_inference.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/inference.py tests/test_inference.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/inference.py tests/test_inference.py
git commit -m "feat: add single-pass bf16/float32 T-grid inference and validation logit extraction"
```

---

### Task 5: Colab Worker, Stateless Colab Orchestrator & Inference CLI (`colab_worker.py`, `colab_runner.py`, `scripts/run_inference.py`)

**Files:**
- Create: `src/posttrain_rt/colab_worker.py`
- Create: `src/posttrain_rt/colab_runner.py`
- Create: `scripts/run_inference.py`
- Test: `tests/test_colab_runner.py`

**Interfaces:**
- Consumes: `posttrain_rt.config`, `posttrain_rt.inference`.
- Produces:
  - `src/posttrain_rt/colab_worker.py`: CLI `python -m posttrain_rt.colab_worker --family ... --stage ... --corpus ... --prompt-mode ... --input-dir ... --output-dir ... [--extract-val-logits] [--purge-hf-cache]`. Writes outputs atomically (`.tmp` → `os.replace`) and writes SHA-256 manifest JSON with **relative paths only**. Purges `/root/.cache/huggingface/hub` + `gc.collect()` + `torch.cuda.empty_cache()` when `--purge-hf-cache` is passed.
  - `src/posttrain_rt/colab_runner.py`:
    - `sha256_file(path: Path) -> str`
    - `is_valid_manifest_output(artifact_path: Path, manifest_path: Path, expected_prompt_mode: PromptMode) -> bool`
    - `class ColabSession`: context manager wrapping `/home/ersoy/code/global_venv/bin/colab` (`sessions`, `new -s <name> --gpu L4|A100`, `ensure_olmo3_support()`, `upload`, `exec_code`, `download`, `stop`), installing temporary `SIGINT`/`SIGTERM` handlers that stop the VM before re-raising.
    - `run_remote_inference(specs: Sequence[CheckpointSpec], corpora: Sequence[CorpusName], prompt_mode: PromptMode, processed_root: Path, outputs_root: Path, project_root: Path, gpu: Literal["L4", "A100"] = "L4", force: bool = False, extract_val_logits: bool = True, colab_bin: str = "/home/ersoy/code/global_venv/bin/colab") -> list[Path]` — skips only pairs passing `is_valid_manifest_output`; downloads each `(checkpoint, corpus)` Parquet + manifest immediately after it completes; purges VM HF cache after each checkpoint finishes all corpora + val logits.
  - `scripts/run_inference.py`: CLI `--prompt-mode raw|minimal_chat [--family olmo2_7b|olmo3_7b|all] [--stage base|sft|dpo|rlvr|all] [--corpora ...] [--gpu L4|A100] [--force]`.

- [x] **Step 1: Write the failing tests in `tests/test_colab_runner.py`**

Include tests verifying:
1. `test_colab_session_always_stops_on_normal_exit_and_exception`: mock `subprocess.run`; verify `colab new -s ... --gpu L4` and `colab stop -s ...` are called in order both on normal exit and when body raises `RuntimeError`.
2. `test_colab_session_stops_on_sigterm`: trigger installed `SIGTERM` handler inside `with ColabSession(...)`; verify `colab stop -s ...` is called.
3. `test_is_valid_manifest_output_detects_corruption_and_prompt_mismatch`: write valid Parquet + matching SHA-256 manifest → returns `True`; mutate 1 byte of Parquet → returns `False`; mismatch `prompt_mode` → returns `False`; verify manifest JSON contains no `/home/` or `ersoy` substrings.
4. `test_run_remote_inference_resumes_valid_and_reruns_corrupt_and_purges_cache`: mock `ColabSession`; seed 1 valid `(olmo2_7b, base, provo)` pair and 1 corrupt `(olmo2_7b, base, geco)` pair; verify `provo` is skipped, `geco` is executed and downloaded immediately, and `--purge-hf-cache` is passed on the checkpoint's final remote call.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_colab_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.colab_runner'`.

- [x] **Step 3: Implement `colab_worker.py`, `colab_runner.py`, and `scripts/run_inference.py`**

Ensure `ColabSession.upload` packages `src/posttrain_rt` cleanly (e.g., tar.gz extracted to `/content/f1_work/code` and added to `PYTHONPATH`) and `ensure_olmo3_support()` checks `from transformers.models.olmo3 import Olmo3ForCausalLM` on the VM and runs `colab install "transformers>=5.0.0,<6" accelerate pyarrow` only if missing. Never write absolute user paths into manifests.

- [x] **Step 4: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_colab_runner.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/colab_worker.py src/posttrain_rt/colab_runner.py scripts/run_inference.py tests/test_colab_runner.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/colab_worker.py src/posttrain_rt/colab_runner.py scripts/run_inference.py tests/test_colab_runner.py
git commit -m "feat: add Colab worker, stateless orchestrator with resume/stop guards, and inference CLI"
```

---

### Task 6: WP1.1 & WP1.4 Pilot Runner (`scripts/run_pilot.py`)

**Files:**
- Create: `src/posttrain_rt/pilot.py`
- Create: `scripts/run_pilot.py`
- Test: `tests/test_pilot.py`

**Interfaces:**
- Consumes: `posttrain_rt.config`, `posttrain_rt.colab_runner`.
- Produces (`src/posttrain_rt/pilot.py`):
  - `compare_prompt_modes(raw_df: pd.DataFrame, chat_df: pd.DataFrame) -> dict[str, float]` — computes `ppl_word_raw`, `ppl_word_chat`, `ppl_token_raw`, `ppl_token_chat`, `pearson_r`, `spearman_r`, `mean_surprisal_diff_bits`, `first5_mean_diff_bits`, `n_words`.
  - `render_chat_pilot_markdown(results: Mapping[str, Mapping[str, float]]) -> str` — renders a clean, double-blind Markdown comparison table for the WP1.4 human approval gate.
  - `scripts/run_pilot.py [--gpu L4|A100] [--skip-chat-pilot]`: runs Colab L4 pilot on Provo for `OLMo-2` (`base`, `rlvr`) and `Olmo-3` (`base`, `rlvr`) under `raw` and `minimal_chat`, writing `outputs/pilot/throughput_pilot.json`, `outputs/pilot/chat_template_pilot.json`, and `outputs/pilot/chat_template_pilot.md`.

- [x] **Step 1: Write the failing test in `tests/test_pilot.py`**

Test `compare_prompt_modes` on synthetic `raw_df` and `chat_df` (verifying exact `pearson_r == 1.0`, `mean_surprisal_diff_bits == 0.5`, `first5_mean_diff_bits == 0.5`, word vs token PPL formulas) and verify `render_chat_pilot_markdown` outputs a Markdown table containing all 4 pilot rows with zero personal paths/usernames.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_pilot.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.pilot'`.

- [x] **Step 3: Implement `src/posttrain_rt/pilot.py` and `scripts/run_pilot.py`**

Use `scipy.stats.pearsonr` and `scipy.stats.spearmanr` on aligned non-NaN rows (`surprisal_t1_00`), compute both word-level and token-level PPL, and wire `scripts/run_pilot.py` to `run_remote_inference` targeting `provo` into `outputs/pilot/runs/{prompt_mode}/`.

- [x] **Step 4: Run tests, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest tests/test_pilot.py -v
/home/ersoy/code/global_venv/bin/ruff check src/posttrain_rt/pilot.py scripts/run_pilot.py tests/test_pilot.py
/home/ersoy/code/global_venv/bin/mypy
```
Expected: all PASS, 0 errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/pilot.py scripts/run_pilot.py tests/test_pilot.py
git commit -m "feat: add WP1.1 throughput and WP1.4 chat-template pilot comparison runner"
```

---

### Task 7: WP2.2 & WP2.3 Diagnostics and Plots (`diagnostics.py` + `scripts/run_diagnostics.py`)

**Files:**
- Create: `src/posttrain_rt/diagnostics.py`
- Create: `scripts/run_diagnostics.py`
- Test: `tests/test_diagnostics.py`

**Interfaces:**
- Consumes: `posttrain_rt.config` (`CHECKPOINTS`, `CleaningConfig`).
- Produces (`src/posttrain_rt/diagnostics.py`):
  - `compute_stage_summaries(inference_root: Path) -> pd.DataFrame` — columns: `family`, `stage`, `corpus`, `n_words`, `n_subtokens_total`, `ppl_word` ($2^{\bar{s}_{\text{word}}}$), `ppl_token` ($2^{\sum s / \sum n_{\text{subtokens}}}$), `mean_entropy_first`, `mean_entropy_mean`.
  - `plot_ppl_by_stage(summary_df: pd.DataFrame, out_path: Path) -> Path` — saves 300 DPI double-blind PNG (`matplotlib` Agg backend) showing stage curves for both families and corpora (word & token PPL panels).
  - `plot_entropy_by_stage(summary_df: pd.DataFrame, out_path: Path) -> Path` — saves 300 DPI double-blind PNG comparing `mean_entropy_first` and `mean_entropy_mean` across stages.
  - `build_spike_audit(inference_root: Path, out_path: Path) -> pd.DataFrame` — flags rows where `surprisal_t1_00 > p99.9`, `n_subtokens == 0`, or `window_boundary == True` with `surprisal_t1_00 > passage_mean + 3 * passage_std`; saves CSV.
  - `build_cleaning_audit(rt_df: pd.DataFrame, inf_df: pd.DataFrame | None, out_path: Path, cfg: CleaningConfig = CleaningConfig(), max_rows: int = 500) -> pd.DataFrame` — selects suspicious rows (`has_attached_punct`, `has_non_alpha`, `is_oov_freq`, `punctuation_merged`, or non-NaN `RT < min_rt_ms` / `RT > max_rt_ms`), caps at `max_rows`, saves CSV.
  - `scripts/run_diagnostics.py [--inference-dir outputs/inference] [--processed-dir data/processed] [--out-dir outputs/diagnostics]`.

- [x] **Step 1: Write the failing tests in `tests/test_diagnostics.py`**

Create synthetic `outputs/inference/{family}/{stage}/{corpus}.parquet` and `rt_df` fixtures and assert:
1. `compute_stage_summaries` matches hand-calculated `ppl_word` and `ppl_token` (specifically verifying `ppl_word != ppl_token` when `n_subtokens > 1`).
2. `plot_ppl_by_stage` and `plot_entropy_by_stage` produce non-empty `.png` files under headless `Agg` backend.
3. `build_spike_audit` catches an injected `n_subtokens == 0` row and an injected `window_boundary=True` +5σ spike row.
4. `build_cleaning_audit` captures `has_attached_punct`, `punctuation_merged`, `is_oov_freq`, and out-of-range RT rows, enforces `len(out) <= max_rows`, and contains zero `/home/` paths.

- [x] **Step 2: Run test to verify it fails**

Run: `/home/ersoy/code/global_venv/bin/pytest tests/test_diagnostics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'posttrain_rt.diagnostics'`.

- [x] **Step 3: Implement `src/posttrain_rt/diagnostics.py` and `scripts/run_diagnostics.py`**

Force `matplotlib.use("Agg")` before importing `pyplot` so headless WSL2 runs cleanly without display errors.

- [x] **Step 4: Run full local test suite, ruff, and mypy**

Run:
```bash
/home/ersoy/code/global_venv/bin/pytest -v
/home/ersoy/code/global_venv/bin/ruff check .
/home/ersoy/code/global_venv/bin/mypy
```
Expected: ALL tests PASS, 0 lint errors, 0 mypy errors.

- [x] **Step 5: Commit**

```bash
git add src/posttrain_rt/diagnostics.py scripts/run_diagnostics.py tests/test_diagnostics.py
git commit -m "feat: add WP2.2 PPL/entropy diagnostics plots and WP2.3 cleaning audit exports"
```

---

### Task 8: Live Execution — WP1.2 Corpora Prep, WP1.1/WP1.4 Colab L4 Pilot, Human Gate & WP2.1–WP2.3 Full Run

**Files:**
- Data outputs (git-ignored): `data/processed/*`, `outputs/pilot/*`, `outputs/inference/*`, `outputs/validation_logits/*`, `outputs/diagnostics/*`

**Interfaces:**
- Consumes: `scripts/prepare_corpora.py`, `scripts/run_pilot.py`, `scripts/run_inference.py`, `scripts/run_diagnostics.py`.
- Produces: frozen Faz 1 + Faz 2 datasets, pilot decision report, 8×4 surprisal/$H(P)$/21-$T$ Parquets + validation logit `.npz` archives, WP2.2 plots, and WP2.3 [E] audit CSVs.

- [x] **Step 1: Execute WP1.2–WP1.3 corpus preparation**

Run:
```bash
/home/ersoy/code/global_venv/bin/python scripts/prepare_corpora.py
```
Expected: exit 0; `data/processed/corpora_manifest.json`, `validation_subset.parquet`, `validation_passages.parquet`, `{provo,geco,meco_en,natural_stories}_{rt,texts,passages}.parquet`, and `outputs/diagnostics/corpora_summary.csv` created with non-zero rows and zero offset-alignment mismatches.

- [x] **Step 2: Execute WP1.1 throughput + WP1.4 chat-template pilot on Google Colab L4**

Run:
```bash
/home/ersoy/code/global_venv/bin/python scripts/run_pilot.py --gpu L4
/home/ersoy/code/global_venv/bin/colab sessions
```
Expected: exit 0; `outputs/pilot/throughput_pilot.json` shows peak VRAM `< 20 GB` on L4, `outputs/pilot/chat_template_pilot.md` generated, and `colab sessions` reports **0 active sessions** (VM cleanly stopped).

- [x] **Step 3: HUMAN GATE — Lock `prompt_mode` (`raw` vs `minimal_chat`)** (`raw` locked)

Present `outputs/pilot/chat_template_pilot.md` and `outputs/pilot/throughput_pilot.json` to the developer and wait for explicit approval of `--prompt-mode` before launching the 8-checkpoint full run.

- [x] **Step 4: Execute WP2.1 full 8 checkpoint × 4 corpora inference + validation logits on Colab L4 (or A100)** (completed via Modal `--backend modal --prompt-mode raw --gpu auto`)

Run:
```bash
/home/ersoy/code/global_venv/bin/python scripts/run_inference.py --prompt-mode <LOCKED_MODE> --family all --stage all --gpu L4
/home/ersoy/code/global_venv/bin/colab sessions
/home/ersoy/code/global_venv/bin/colab usage
```
Expected: 32 `(checkpoint, corpus)` Parquets + manifests and 8 `val_logits.npz` + manifests (all `max_abs_err_bits < 2e-2`), `colab sessions` shows **0 active sessions**.

- [x] **Step 5: Execute WP2.2–WP2.3 diagnostics & verify outputs**

Run:
```bash
/home/ersoy/code/global_venv/bin/python scripts/run_diagnostics.py
```
Expected: `outputs/diagnostics/ppl_by_stage.png`, `outputs/diagnostics/entropy_by_stage.png`, `outputs/diagnostics/spike_audit.csv`, and `outputs/diagnostics/cleaning_audit_{corpus}.csv` generated cleanly and ready for [E] WP2.3 review and Faz 3 planning.
