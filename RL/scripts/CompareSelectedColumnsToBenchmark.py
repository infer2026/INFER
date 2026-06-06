"""
Compare selected_columns_*.xlsx strategy sheets against a benchmark CSV, then
append AggregatedComparison and optionally write a per-dataset summary workbook.

Replaces the two-step flow of CompareFullWeightToBenchmark.py (selected_columns
profile) followed by AggregateCompareBenchmark.py.

Examples:
  python3 RL/scripts/CompareSelectedColumnsToBenchmark.py \\
    --excel_path scripts/inferences/log_<date>_<id>/selected_columns_XGBoost_PPO.xlsx \\
    --benchmark_csv other_work/mafese/mafese_benchmark_results.csv

  python3 RL/scripts/CompareSelectedColumnsToBenchmark.py \\
    --excel_path scripts/inferences/log_<date>_<id>/selected_columns_XGBoost_PPO.xlsx \\
    --benchmark_csv other_work/mafese/mafese_benchmark_results.csv
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from AggregateCompareBenchmark import (  # noqa: E402
    AGGREGATED_SHEET_NAME,
    aggregate_workbook,
    dedupe_normalized_rows,
    summarize_workbook,
)

METRICS = ("auc", "accuracy", "f1")
BENCHMARK_PREFIXES = ("openfe", "mafese", "llmfe")
OUTPUT_STEM = "compare_selected"
METRIC_PREFIX = "mean_test"
# Keep in sync with RL/scripts/SelectBestColumns.py strategy_names / XLSX sheets.
STRATEGY_SHEETS = (
    "Strategy1_BestFile",
    "Strategy2_FeatureSelection",
    "Strategy3_TopKEnsemble",
    "Strategy3_5_CaruanaEnsemble",
    "Strategy4_LRStacking",
    "Strategy5_NNLSWeightedEnsemble",
    "MeanOfStrategies",
    "SuperLearner_NNLS",
    "SuperLearner_LR",
    "Blend_S4_S5",
)
REQUIRED_COLUMNS = ("dataset_name", *(f"{METRIC_PREFIX}_{m}" for m in METRICS))
METRIC_COLUMNS = {m: f"{METRIC_PREFIX}_{m}" for m in METRICS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare SelectBestColumns strategy sheets against a benchmark CSV, "
            "append AggregatedComparison, and optionally write a summary workbook."
        )
    )
    parser.add_argument(
        "--excel_path",
        required=True,
        help="Path to selected_columns_*.xlsx from SelectBestColumns.",
    )
    parser.add_argument(
        "--benchmark_csv",
        "--openfe_csv_path",
        dest="benchmark_csv",
        required=True,
        help="Path to benchmark CSV (e.g. openfe, mafese, or llmfe results).",
    )
    parser.add_argument(
        "--model",
        default="auto",
        choices=("auto", "xgb", "rf"),
        help="Classifier in benchmark CSV (default: auto from excel filename).",
    )
    parser.add_argument(
        "--benchmark_prefix",
        default="auto",
        choices=("auto", *BENCHMARK_PREFIXES),
        help="Benchmark column prefix (default: auto-detect from CSV).",
    )
    parser.add_argument(
        "--output_xlsx",
        default=None,
        help="Optional output Excel path (default: compare_selected_vs_<prefix>_<model>.xlsx).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Also write summary_<model>_<prefix>.xlsx with per-dataset AUC for "
            "Strategy3/4/5, MeanOfStrategies, and the benchmark paper."
        ),
    )
    return parser.parse_args()


def normalize_dataset_name(name: str) -> str:
    if pd.isna(name):
        return ""
    return re.sub(r"[\s\-_]+", "", str(name).strip().lower())


def detect_model_from_excel_name(excel_path: Path) -> str:
    name = excel_path.name.lower()
    m = re.search(r"_vs_(?:openfe|mafese|llmfe)_(xgb|rf)(?:\.xlsx)?$", name)
    if m:
        return m.group(1)
    has_xgb = any(t in name for t in ("xgboost", "xgb"))
    has_rf = any(
        t in name for t in ("randomforest", "random_forest", "random-forest", "rf")
    )
    if has_xgb and not has_rf:
        return "xgb"
    if has_rf and not has_xgb:
        return "rf"
    raise ValueError(
        "Could not auto-detect model from Excel filename. Use --model xgb or --model rf."
    )


def benchmark_columns(model: str, prefix: str) -> tuple[str, ...]:
    return (
        "dataset_name",
        f"{prefix}_{model}_auc",
        f"{prefix}_{model}_accuracy",
        f"{prefix}_{model}_f1",
    )


def assert_columns(df: pd.DataFrame, required: tuple[str, ...], source: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def resolve_sheet_name(excel_path: Path, requested: str) -> str:
    names = pd.ExcelFile(excel_path).sheet_names
    if requested in names:
        return requested
    by_lower = {s.lower(): s for s in names}
    if requested.lower() in by_lower:
        return by_lower[requested.lower()]
    raise ValueError(f"Worksheet '{requested}' not found. Available sheets: {names}")


def list_strategy_sheets(excel_path: Path) -> list[str]:
    by_lower = {s.lower(): s for s in pd.ExcelFile(excel_path).sheet_names}
    strategy_sheets = [
        by_lower[n.lower()] for n in STRATEGY_SHEETS if n.lower() in by_lower
    ]
    if not strategy_sheets:
        raise ValueError(
            f"No strategy sheets in {excel_path}. Expected: {STRATEGY_SHEETS}"
        )
    return strategy_sheets


def build_comparison(
    excel_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    model: str,
    benchmark_prefix: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    excel_work = excel_df[list(REQUIRED_COLUMNS)].copy()
    excel_work["normalized_dataset"] = excel_work["dataset_name"].map(
        normalize_dataset_name
    )

    bench_cols = benchmark_columns(model, benchmark_prefix)
    bench_work = benchmark_df[list(bench_cols)].copy()
    bench_work["normalized_dataset"] = bench_work["dataset_name"].map(
        normalize_dataset_name
    )

    excel_work = dedupe_normalized_rows(excel_work, "dataset_name")
    bench_work = dedupe_normalized_rows(bench_work, "dataset_name")

    metric_bench_cols = {m: f"{benchmark_prefix}_{model}_{m}" for m in METRICS}

    merged = (
        excel_work.rename(columns={"dataset_name": "excel_dataset_name"})
        .merge(
            bench_work.rename(columns={"dataset_name": "benchmark_dataset_name"}),
            on="normalized_dataset",
            how="outer",
            indicator=True,
        )
        .assign(
            join_status=lambda df: df["_merge"].map(
                {
                    "both": "matched",
                    "left_only": "missing_in_benchmark",
                    "right_only": "missing_in_excel",
                }
            )
        )
    )

    matched = merged[merged["join_status"] == "matched"].copy()

    for metric in METRICS:
        ex_col, bn_col = METRIC_COLUMNS[metric], metric_bench_cols[metric]
        matched[f"excel_{ex_col}"] = pd.to_numeric(matched[ex_col], errors="coerce")
        matched[f"bench__{bn_col}"] = pd.to_numeric(matched[bn_col], errors="coerce")

    keep = np.ones(len(matched), dtype=bool)
    for metric in METRICS:
        ex_col, bn_col = METRIC_COLUMNS[metric], metric_bench_cols[metric]
        keep &= matched[f"excel_{ex_col}"].notna() & matched[f"bench__{bn_col}"].notna()

    skipped = int((~keep).sum())
    matched = matched[keep].copy()

    for metric in METRICS:
        ex_col = f"excel_{METRIC_COLUMNS[metric]}"
        bn_col = f"bench__{metric_bench_cols[metric]}"
        out_bench = metric_bench_cols[metric]
        delta_col = f"delta_{metric}"
        rel_col = f"relative_delta_{metric}_pct"

        matched[out_bench] = matched[bn_col]
        matched[delta_col] = matched[ex_col] - matched[bn_col]
        ref = matched[bn_col]
        matched[rel_col] = np.where(
            ref.isna() | (ref == 0),
            np.nan,
            (matched[delta_col] / ref) * 100.0,
        )

    matched["avg_delta"] = matched[[f"delta_{m}" for m in METRICS]].mean(axis=1)
    matched["avg_relative_delta_pct"] = matched[
        [f"relative_delta_{m}_pct" for m in METRICS]
    ].mean(axis=1)
    matched["winner_count_excel"] = (
        (matched["delta_auc"] > 0).astype(int)
        + (matched["delta_accuracy"] > 0).astype(int)
        + (matched["delta_f1"] > 0).astype(int)
    )
    matched["winner_count_benchmark"] = (
        (matched["delta_auc"] < 0).astype(int)
        + (matched["delta_accuracy"] < 0).astype(int)
        + (matched["delta_f1"] < 0).astype(int)
    )

    result_columns = [
        "normalized_dataset",
        "excel_dataset_name",
        "benchmark_dataset_name",
        "join_status",
    ]
    for metric in METRICS:
        result_columns.extend(
            [
                f"excel_{METRIC_COLUMNS[metric]}",
                metric_bench_cols[metric],
                f"delta_{metric}",
                f"relative_delta_{metric}_pct",
            ]
        )
    result_columns.extend(
        [
            "avg_delta",
            "avg_relative_delta_pct",
            "winner_count_excel",
            "winner_count_benchmark",
        ]
    )

    final_df = (
        matched[result_columns]
        .sort_values("avg_delta", ascending=False)
        .reset_index(drop=True)
    )

    return final_df, {
        "excel_rows": len(excel_df),
        "benchmark_rows": len(benchmark_df),
        "matched_rows_before_metric_filter": int(
            (merged["join_status"] == "matched").sum()
        ),
        "matched_rows": len(final_df),
        "missing_in_benchmark": int(
            (merged["join_status"] == "missing_in_benchmark").sum()
        ),
        "missing_in_excel": int((merged["join_status"] == "missing_in_excel").sum()),
        "skipped_missing_metric_rows": skipped,
    }


def print_summary(
    counts: dict[str, int],
    result_df: pd.DataFrame,
    sheet_name: str,
) -> None:
    print(f"\n--- Sheet: {sheet_name} ---")
    print(f"=== Comparison Summary ({sheet_name}) ===")
    for key in (
        "excel_rows",
        "benchmark_rows",
        "matched_rows_before_metric_filter",
        "matched_rows",
        "missing_in_benchmark",
        "missing_in_excel",
        "skipped_missing_metric_rows",
    ):
        print(f"{key}: {counts[key]}")

    if result_df.empty:
        print("No matched rows to summarize.")
        return

    for metric in METRICS:
        print(
            f"mean_delta_{metric}: {result_df[f'delta_{metric}'].mean():.6f}, "
            f"mean_relative_delta_{metric}_pct: "
            f"{result_df[f'relative_delta_{metric}_pct'].mean():.4f}%"
        )
    print(
        f"mean_avg_delta: {result_df['avg_delta'].mean():.6f}, "
        f"mean_avg_relative_delta_pct: "
        f"{result_df['avg_relative_delta_pct'].mean():.4f}%"
    )


def main() -> None:
    args = parse_args()
    excel_path = Path(args.excel_path).expanduser().resolve()
    benchmark_path = Path(args.benchmark_csv).expanduser().resolve()

    if "selected_columns" not in excel_path.name.lower():
        raise ValueError(
            f"Expected a selected_columns_*.xlsx file, got: {excel_path.name}"
        )

    model = args.model
    if model == "auto":
        model = detect_model_from_excel_name(excel_path)
        print(f"Auto-detected model: {model}")

    benchmark_df = pd.read_csv(benchmark_path)
    benchmark_prefix = args.benchmark_prefix
    if benchmark_prefix == "auto":
        candidates = [
            p
            for p in BENCHMARK_PREFIXES
            if all(c in benchmark_df.columns for c in benchmark_columns(model, p))
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Could not auto-detect benchmark prefix for model '{model}': "
                f"found {candidates or 'none'}. Set --benchmark_prefix explicitly."
            )
        benchmark_prefix = candidates[0]
    print(f"Benchmark column prefix: {benchmark_prefix}")

    bench_required = benchmark_columns(model, benchmark_prefix)
    assert_columns(
        benchmark_df, bench_required, f"Benchmark CSV ({benchmark_prefix}, {model})"
    )

    sheets_to_compare = list_strategy_sheets(excel_path)
    comparison_sheets: dict[str, pd.DataFrame] = {}
    inner_cv_by_dataset: dict[str, dict[str, float]] = {}

    for sheet in sheets_to_compare:
        resolved = resolve_sheet_name(excel_path, sheet)
        excel_df = pd.read_excel(excel_path, sheet_name=resolved)
        assert_columns(excel_df, REQUIRED_COLUMNS, f"Excel sheet '{resolved}'")

        if "mean_best_inner_cv_auc" in excel_df.columns:
            norm_col = excel_df["dataset_name"].map(normalize_dataset_name)
            for nd, val in zip(norm_col, excel_df["mean_best_inner_cv_auc"]):
                if pd.notna(val):
                    inner_cv_by_dataset.setdefault(nd, {})[resolved] = float(val)

        result_df, counts = build_comparison(
            excel_df,
            benchmark_df,
            model,
            benchmark_prefix,
        )
        comparison_sheets[resolved] = result_df
        print_summary(counts, result_df, resolved)

    best_inner_cv_strategy: dict[str, str] = {
        nd: max(strat_aucs, key=strat_aucs.__getitem__)
        for nd, strat_aucs in inner_cv_by_dataset.items()
        if strat_aucs
    }

    output_xlsx = (
        Path(args.output_xlsx).expanduser().resolve()
        if args.output_xlsx
        else excel_path.parent / f"{OUTPUT_STEM}_vs_{benchmark_prefix}_{model}.xlsx"
    )
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        for name, df in comparison_sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

    print(
        f"\nSaved comparison Excel ({len(comparison_sheets)} sheet(s)): {output_xlsx}"
    )

    aggregate_workbook(
        output_xlsx,
        model=model,
        benchmark_prefix=benchmark_prefix,
        sheets=comparison_sheets,
        best_inner_cv_strategy=best_inner_cv_strategy or None,
    )
    print(
        f"Appended aggregated summary sheet '{AGGREGATED_SHEET_NAME}' "
        f"to: {output_xlsx}"
    )

    if args.summary:
        summary_path = summarize_workbook(
            output_xlsx,
            model=model,
            benchmark_prefix=benchmark_prefix,
        )
        print(f"Wrote per-dataset summary: {summary_path}")


if __name__ == "__main__":
    main()
