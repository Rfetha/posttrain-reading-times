"""CLI orchestrator for WP4.1-WP4.2 temperature scaling, nested-CV T*, and equal-PPL suites."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast, get_args

import pandas as pd

import posttrain_rt.modal_runner as modal_runner
import posttrain_rt.temperature as temp_mod
from posttrain_rt.config import (
    FAMILY_CLI_CHOICES,
    OPEN_CORPORA,
    CheckpointSpec,
    CorpusName,
    FamilyName,
    StageName,
    families_from_cli,
    get_checkpoint,
)
from posttrain_rt.lme_cv import ComparisonResult, ModelingConfig, sanitize_error_text

logger = logging.getLogger(__name__)

_ALL_CORPUS_CHOICES: tuple[CorpusName, ...] = get_args(CorpusName)
_STAGE_ORDER: tuple[StageName, ...] = ("base", "sft", "dpo", "rlvr")
_TAIL_GRID_LOW_MIN: float = 0.50
_TAIL_GRID_HIGH_MAX: float = 2.50


class _NestedCellState:
    """Intermediate state for one ``(family, stage, corpus)`` nested-CV cell."""

    __slots__ = (
        "inf_df",
        "boundary_hit",
        "initial_needs_tail_scan",
        "comp_t1",
        "aligned_t1",
        "summary_row",
    )

    def __init__(
        self,
        *,
        inf_df: pd.DataFrame,
        boundary_hit: Literal["none", "low", "high"],
        initial_needs_tail_scan: bool,
        comp_t1: ComparisonResult,
        aligned_t1: pd.DataFrame,
        summary_row: dict[str, object],
    ) -> None:
        self.inf_df = inf_df
        self.boundary_hit = boundary_hit
        self.initial_needs_tail_scan = initial_needs_tail_scan
        self.comp_t1 = comp_t1
        self.aligned_t1 = aligned_t1
        self.summary_row = summary_row


def _write_text_atomic(target_path: Path, text: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_parser(default_root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run WP4.1-WP4.2 nested-CV T*, bidirectional T_eq, and H3 matrix report."
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        choices=list(_ALL_CORPUS_CHOICES),
        default=None,
        help="Corpora to evaluate (default: all 4 open corpora).",
    )
    parser.add_argument(
        "--family",
        choices=list(FAMILY_CLI_CHOICES),
        default="all",
        help="Model family filter (default: all).",
    )
    parser.add_argument(
        "--run-tail-scan",
        action="store_true",
        help="Dispatch Modal tail-temperature scoring for boundary or out-of-range roots.",
    )
    parser.add_argument(
        "--gpu",
        choices=["auto", "L4", "A100"],
        default="auto",
        help="Modal GPU tier when --run-tail-scan is enabled (default: auto).",
    )
    parser.add_argument(
        "--julia-bin",
        type=str,
        default="julia",
        help="Path or name of Julia executable (default: julia).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=default_root / "data" / "processed",
        help="Processed corpus Parquet directory (default: data/processed).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=default_root / "outputs",
        help="Root outputs directory (default: outputs).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Julia batch work directory root (default: <outputs-dir>/temperature/runs).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run cached Modal tail scans and Julia batches.",
    )
    return parser


def _validate_inputs(
    *,
    families: Sequence[FamilyName],
    corpora: Sequence[CorpusName],
    processed_dir: Path,
    outputs_dir: Path,
) -> None:
    missing: list[str] = []
    for corpus in corpora:
        for suffix in ("texts", "rt"):
            p = processed_dir / f"{corpus}_{suffix}.parquet"
            if not p.is_file():
                missing.append(f"processed/{corpus}_{suffix}.parquet")

    for family in families:
        for stage in _STAGE_ORDER:
            val_path = outputs_dir / "validation_logits" / family / stage / "val_logits.npz"
            if not val_path.is_file():
                missing.append(f"validation_logits/{family}/{stage}/val_logits.npz")
            for corpus in corpora:
                inf_path = outputs_dir / "inference" / family / stage / f"{corpus}.parquet"
                if not inf_path.is_file():
                    missing.append(f"inference/{family}/{stage}/{corpus}.parquet")

    if missing:
        preview = ", ".join(missing[:6])
        more = f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""
        raise FileNotFoundError(
            sanitize_error_text(
                f"Missing required input files for temperature pipeline: {preview}{more}"
            )
        )


def _run_nested_cell(
    *,
    family: FamilyName,
    stage: StageName,
    corpus: CorpusName,
    rt_df: pd.DataFrame,
    texts_df: pd.DataFrame,
    inf_df: pd.DataFrame,
    cfg: ModelingConfig,
    candidate_temps: Sequence[float],
    tstar_work_dir: Path,
    t1_work_dir: Path,
    julia_bin: str,
    force: bool,
    base_delta_ll: float | None,
    cached_comp_t1: ComparisonResult | None = None,
    cached_aligned_t1: pd.DataFrame | None = None,
    initial_needs_tail_scan: bool | None = None,
    used_tail_scan: bool = False,
) -> _NestedCellState:
    folds_df, boundary_hit = temp_mod.select_nested_tstar(
        rt_df,
        inf_df,
        texts_df,
        cfg,
        candidate_temps=candidate_temps,
        n_inner_splits=5,
    )
    tstar_by_fold = {
        int(row["fold_id"]): float(row["tstar"]) for _, row in folds_df.iterrows()
    }
    comp_tstar, aligned_tstar = temp_mod.evaluate_nested_tstar_outer_with_obs(
        rt_df=rt_df,
        inf_df=inf_df,
        texts_df=texts_df,
        cfg=cfg,
        tstar_by_fold=tstar_by_fold,
        family=family,
        stage=stage,
        corpus=corpus,
        work_dir=tstar_work_dir,
        julia_bin=julia_bin,
        force=force,
    )

    if cached_comp_t1 is not None and cached_aligned_t1 is not None:
        comp_t1 = cached_comp_t1
        aligned_t1 = cached_aligned_t1
    else:
        t1_by_fold = {fid: 1.00 for fid in tstar_by_fold}
        comp_t1, aligned_t1 = temp_mod.evaluate_nested_tstar_outer_with_obs(
            rt_df=rt_df,
            inf_df=inf_df,
            texts_df=texts_df,
            cfg=cfg,
            tstar_by_fold=t1_by_fold,
            family=family,
            stage=stage,
            corpus=corpus,
            work_dir=t1_work_dir,
            julia_bin=julia_bin,
            force=force,
        )

    eff_base_ll = float(comp_t1.mean_delta_ll) if stage == "base" else float(
        base_delta_ll if base_delta_ll is not None else float("nan")
    )
    curr_needs = boundary_hit != "none"
    eff_needs = (
        (initial_needs_tail_scan or curr_needs)
        if initial_needs_tail_scan is not None
        else curr_needs
    )

    summary_row = temp_mod.summarize_nested_tstar_cell(
        family=family,
        stage=stage,
        corpus=corpus,
        tstar_by_fold=tstar_by_fold,
        boundary_hit=boundary_hit,
        needs_tail_scan=eff_needs,
        used_tail_scan=used_tail_scan,
        comp_tstar=comp_tstar,
        comp_t1=comp_t1,
        base_delta_ll=eff_base_ll,
        aligned_tstar=aligned_tstar,
        aligned_t1=aligned_t1,
    )
    return _NestedCellState(
        inf_df=inf_df,
        boundary_hit=boundary_hit,
        initial_needs_tail_scan=eff_needs,
        comp_t1=comp_t1,
        aligned_t1=aligned_t1,
        summary_row=summary_row,
    )


def _classify_root_side(val: object) -> Literal["low", "high"] | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    if fval < _TAIL_GRID_LOW_MIN:
        return "low"
    if fval > _TAIL_GRID_HIGH_MAX:
        return "high"
    return None


def _collect_tail_scan_targets(
    *,
    families: Sequence[FamilyName],
    corpora: Sequence[CorpusName],
    calib_df: pd.DataFrame,
    cell_states: dict[tuple[FamilyName, StageName, CorpusName], _NestedCellState],
) -> list[tuple[CheckpointSpec, CorpusName, Literal["low", "high"], tuple[float, ...]]]:
    ordered_keys: dict[tuple[FamilyName, StageName, CorpusName, Literal["low", "high"]], None] = {}

    for family in families:
        for corpus in corpora:
            for stage in _STAGE_ORDER:
                state = cell_states[(family, stage, corpus)]
                if state.boundary_hit in ("low", "high"):
                    ordered_keys[(family, stage, corpus, state.boundary_hit)] = None

    for _, row in calib_df.iterrows():
        fam = cast(FamilyName, str(row["family"]))
        stg = cast(StageName, str(row["stage"]))
        for col in ("teq_low_base", "teq_high_base"):
            side = _classify_root_side(row.get(col))
            if side is not None:
                for corpus in corpora:
                    ordered_keys[(fam, "base", corpus, side)] = None
        for col in ("t_common_low", "t_common_high"):
            side = _classify_root_side(row.get(col))
            if side is not None:
                for corpus in corpora:
                    ordered_keys[(fam, stg, corpus, side)] = None

    targets: list[tuple[CheckpointSpec, CorpusName, Literal["low", "high"], tuple[float, ...]]] = []
    for fam, stg, corpus, side in ordered_keys:
        grid = temp_mod.TAIL_LOW_GRID if side == "low" else temp_mod.TAIL_HIGH_GRID
        targets.append((get_checkpoint(fam, stg), corpus, side, grid))
    return targets


def main(argv: Sequence[str] | None = None) -> int:
    """Execute WP4.1-WP4.2 calibration, nested-CV T*, optional tail scan, and H3 report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    default_root = Path(__file__).resolve().parents[1]
    parser = _build_parser(default_root)
    args = parser.parse_args(argv)

    processed_dir: Path = args.processed_dir.resolve()
    outputs_dir: Path = args.outputs_dir.resolve()
    out_dir: Path = outputs_dir / "temperature"
    work_root: Path = (args.work_dir or (out_dir / "runs")).resolve()

    corpora: list[CorpusName] = (
        cast(list[CorpusName], list(args.corpora))
        if args.corpora is not None
        else list(OPEN_CORPORA)
    )
    families = list(families_from_cli(args.family))
    run_tail_scan = bool(args.run_tail_scan)
    gpu = cast(modal_runner.ModalGpu, args.gpu)
    julia_bin = str(args.julia_bin)
    force = bool(args.force)

    _validate_inputs(
        families=families,
        corpora=corpora,
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
    )

    # 1. Validation logits calibration & bidirectional T_eq / T_common roots
    calib_by_family: dict[FamilyName, pd.DataFrame] = {}
    for family in families:
        val_npz_by_stage = {
            stage: outputs_dir / "validation_logits" / family / stage / "val_logits.npz"
            for stage in _STAGE_ORDER
        }
        calib_by_family[family] = temp_mod.build_val_logits_calibration_rows(
            family, val_npz_by_stage
        )
    calib_df = (
        pd.concat([calib_by_family[f] for f in families], ignore_index=True)
        if families
        else pd.DataFrame(columns=list(temp_mod.VAL_LOGITS_CALIBRATION_COLUMNS))
    )
    calib_df = calib_df.loc[:, list(temp_mod.VAL_LOGITS_CALIBRATION_COLUMNS)]
    calib_csv = out_dir / "val_logits_calibration.csv"
    _write_text_atomic(calib_csv, calib_df.to_csv(index=False))

    # Load processed corpora once
    corpus_cache: dict[CorpusName, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for corpus in corpora:
        texts_df = pd.read_parquet(processed_dir / f"{corpus}_texts.parquet")
        rt_df = pd.read_parquet(processed_dir / f"{corpus}_rt.parquet")
        corpus_cache[corpus] = (texts_df, rt_df)

    # 2. Nested-CV T* on Wave 1 temperature grid (base first per family x corpus)
    cfg = ModelingConfig()
    cell_states: dict[tuple[FamilyName, StageName, CorpusName], _NestedCellState] = {}
    base_delta_ll_by_key: dict[tuple[FamilyName, CorpusName], float] = {}

    for family in families:
        for corpus in corpora:
            texts_df, rt_df = corpus_cache[corpus]
            for stage in _STAGE_ORDER:
                inf_df = pd.read_parquet(
                    outputs_dir / "inference" / family / stage / f"{corpus}.parquet"
                )
                avail_temps = temp_mod._extract_available_temps(inf_df)
                if not avail_temps:
                    raise ValueError(
                        f"No surprisal temperature columns found for {family}/{stage}/{corpus}."
                    )
                base_ll = (
                    None if stage == "base" else base_delta_ll_by_key[(family, corpus)]
                )
                state = _run_nested_cell(
                    family=family,
                    stage=stage,
                    corpus=corpus,
                    rt_df=rt_df,
                    texts_df=texts_df,
                    inf_df=inf_df,
                    cfg=cfg,
                    candidate_temps=avail_temps,
                    tstar_work_dir=work_root / f"nested_tstar__{family}__{stage}__{corpus}",
                    t1_work_dir=work_root / f"nested_t1__{family}__{stage}__{corpus}",
                    julia_bin=julia_bin,
                    force=force,
                    base_delta_ll=base_ll,
                    used_tail_scan=False,
                )
                cell_states[(family, stage, corpus)] = state
                if stage == "base":
                    base_delta_ll_by_key[(family, corpus)] = float(
                        state.comp_t1.mean_delta_ll
                    )

    # 3. Boundary / out-of-range root detection & optional Modal tail scan
    targets = _collect_tail_scan_targets(
        families=families,
        corpora=corpora,
        calib_df=calib_df,
        cell_states=cell_states,
    )
    if targets and not run_tail_scan:
        labels = [
            f"{spec.family}/{spec.stage}/{corp}:{side}"
            for spec, corp, side, _ in targets
        ]
        logger.warning(
            "Detected %d boundary or out-of-range tail-scan target(s) (%s), but "
            "--run-tail-scan was not set; continuing with existing grid and "
            "used_tail_scan=False.",
            len(targets),
            ", ".join(labels),
        )
    elif targets and run_tail_scan:
        modal_runner.run_modal_tail_scan(
            targets,
            processed_root=processed_dir,
            outputs_root=outputs_dir,
            gpu=gpu,
            force=force,
        )
        sides_by_cell: dict[
            tuple[FamilyName, StageName, CorpusName], list[Literal["low", "high"]]
        ] = {}
        for spec, corp, side, _ in targets:
            sides_by_cell.setdefault((spec.family, spec.stage, corp), []).append(side)

        for family in families:
            for corpus in corpora:
                texts_df, rt_df = corpus_cache[corpus]
                for stage in _STAGE_ORDER:
                    cell_key = (family, stage, corpus)
                    if cell_key not in sides_by_cell:
                        continue
                    prev_state = cell_states[cell_key]
                    tail_dir = outputs_dir / "temperature" / "tail_scans" / family / stage
                    tail_paths = [
                        tail_dir / f"{corpus}_{side}.parquet"
                        for side in sides_by_cell[cell_key]
                        if (tail_dir / f"{corpus}_{side}.parquet").is_file()
                    ]
                    if not tail_paths:
                        continue
                    merged_inf, merged_temps = temp_mod.merge_tail_scan_columns(
                        prev_state.inf_df, tail_paths
                    )
                    base_ll = (
                        None if stage == "base" else base_delta_ll_by_key[(family, corpus)]
                    )
                    updated_state = _run_nested_cell(
                        family=family,
                        stage=stage,
                        corpus=corpus,
                        rt_df=rt_df,
                        texts_df=texts_df,
                        inf_df=merged_inf,
                        cfg=cfg,
                        candidate_temps=merged_temps,
                        tstar_work_dir=(
                            work_root / f"nested_tstar_tail__{family}__{stage}__{corpus}"
                        ),
                        t1_work_dir=work_root / f"nested_t1__{family}__{stage}__{corpus}",
                        julia_bin=julia_bin,
                        force=force,
                        base_delta_ll=base_ll,
                        cached_comp_t1=prev_state.comp_t1,
                        cached_aligned_t1=prev_state.aligned_t1,
                        initial_needs_tail_scan=prev_state.initial_needs_tail_scan,
                        used_tail_scan=True,
                    )
                    cell_states[cell_key] = updated_state
                    if stage == "base":
                        base_delta_ll_by_key[(family, corpus)] = float(
                            updated_state.comp_t1.mean_delta_ll
                        )

    nested_rows = [
        cell_states[(family, stage, corpus)].summary_row
        for family in families
        for corpus in corpora
        for stage in _STAGE_ORDER
    ]
    nested_df = pd.DataFrame(nested_rows, columns=list(temp_mod.NESTED_TSTAR_COLUMNS))
    nested_csv = out_dir / "nested_tstar_results.csv"
    _write_text_atomic(nested_csv, nested_df.to_csv(index=False))

    # 4. Equal-PPL suite (pairwise T_eq and common_ppl with M1 & M1_pmean)
    teq_parts: list[pd.DataFrame] = []
    for family in families:
        fam_calib = calib_by_family[family]
        for corpus in corpora:
            teq_part = temp_mod.evaluate_equal_ppl_suite(
                family=family,
                corpus=corpus,
                teq_rows=fam_calib,
                processed_root=processed_dir,
                outputs_root=outputs_dir,
                work_dir=work_root / f"equal_ppl__{family}__{corpus}",
                julia_bin=julia_bin,
                force=force,
            )
            if not teq_part.empty:
                teq_parts.append(teq_part)

    teq_df = (
        pd.concat(teq_parts, ignore_index=True)
        if teq_parts
        else pd.DataFrame(columns=list(temp_mod.TEQ_EQUAL_PPL_COLUMNS))
    )
    teq_df = teq_df.loc[:, list(temp_mod.TEQ_EQUAL_PPL_COLUMNS)]
    teq_csv = out_dir / "teq_equal_ppl_results.csv"
    _write_text_atomic(teq_csv, teq_df.to_csv(index=False))

    # 5. Primary H3 metric (Delta_matched, paired test) and the H3 matrix report built on it
    matched_df = temp_mod.compute_matched_delta_table(work_root, nested_df)
    matched_csv = out_dir / "matched_delta_results.csv"
    _write_text_atomic(matched_csv, matched_df.to_csv(index=False))
    report_path = out_dir / "h3_matrix_report.md"
    temp_mod.build_h3_matrix_report(nested_df, teq_df, report_path, matched_df=matched_df)

    summary_payload = {
        "families": families,
        "corpora": corpora,
        "n_tail_scan_targets": len(targets),
        "run_tail_scan": run_tail_scan,
        "calibration_rows": int(len(calib_df)),
        "nested_tstar_rows": int(len(nested_df)),
        "equal_ppl_rows": int(len(teq_df)),
        "outputs": [
            calib_csv.name,
            nested_csv.name,
            teq_csv.name,
            matched_csv.name,
            report_path.name,
        ],
    }
    print(json.dumps(summary_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
