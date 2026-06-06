import argparse
import os
import re
import sys
from dataclasses import dataclass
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
)

"""
Compare Excel metrics against a benchmark CSV (OpenFE, Mafese, LLMFE, or any table
with columns {prefix}_{model}_{auc,accuracy,f1}).

Supports two Excel sources:
  - auc_analysis_*_combined.xlsx (CompareEvaluation / AnalyzePklAuc): Aggregated
    sheet with full_weight_max_{auc,accuracy,f1}
  - selected_columns_*.xlsx (SelectBestColumns): per-strategy sheets with
    mean_test_{auc,accuracy,f1}

Examples:
  python3 RL/scripts/CompareFullWeightToBenchmark.py \\
    --excel_path .../auc_analysis_XGBoost_PPO_combined.xlsx \\
    --benchmark_csv RL/other_work/openfe/openfe_benchmark_results.csv \\
    --model auto

  python3 RL/scripts/CompareFullWeightToBenchmark.py \\
    --excel_path .../selected_columns_XGBoost_PPO.xlsx \\
    --benchmark_csv RL/other_work/openfe/openfe_benchmark_results.csv \\
    --excel_kind auto

Writes one Excel file next to the input; selected_columns runs use one sheet per
strategy (Strategy1_BestFile, Strategy2_FeatureSelection, Strategy3_TopKEnsemble,
Strategy3_5_CaruanaEnsemble, Strategy4_LRStacking, Strategy5_NNLSWeightedEnsemble).

To aggregate an existing compare workbook without re-running comparison:
  python3 RL/scripts/AggregateCompareBenchmark.py \\
    --excel_path .../compare_selected_vs_mafese_xgb.xlsx
"""

METRICS = ("auc", "accuracy", "f1")
BENCHMARK_PREFIXES = ("openfe", "mafese", "llmfe")
# Keep in sync with RL/scripts/SelectBestColumns.py strategy_names / XLSX sheets.
STRATEGY_SHEETS = (
    "Strategy1_BestFile",
    "Strategy2_FeatureSelection",
    "Strategy3_TopKEnsemble",
    "Strategy3_5_CaruanaEnsemble",
    "Strategy4_LRStacking",
    "Strategy5_NNLSWeightedEnsemble",
    # Combining strategies (ensembles of strategies) from SelectBestColumns.
    "MeanOfStrategies",
    "SuperLearner_NNLS",
    "SuperLearner_LR",
    "Blend_S4_S5",
)


@dataclass(frozen=True)
class ExcelProfile:
    kind: str
    required_columns: tuple[str, ...]
    metric_columns: dict[str, str]
    output_stem: str


def _profile(kind: str, metric_prefix: str, output_stem: str) -> ExcelProfile:
    metric_columns = {m: f"{metric_prefix}_{m}" for m in METRICS}
    return ExcelProfile(
        kind=kind,
        required_columns=("dataset_name", *metric_columns.values()),
        metric_columns=metric_columns,
        output_stem=output_stem,
    )


EXCEL_PROFILES = {
    "full_weight": _profile("full_weight", "full_weight_max", "compare_full_weight"),
    "selected_columns": _profile("selected_columns", "mean_test", "compare_selected"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Excel metrics (full_weight aggregated or SelectBestColumns "
            "strategy sheets) against benchmark metrics (OpenFE, Mafese, LLMFE)."
        )
    )
    parser.add_argument("--excel_path", required=True, help="Path to Excel input file.")
    parser.add_argument(
        "--benchmark_csv",
        "--openfe_csv_path",
        dest="benchmark_csv",
        required=True,
        help="Path to benchmark CSV (e.g. openfe or mafese results).",
    )
    parser.add_argument(
        "--excel_kind",
        default="auto",
        choices=("auto", "full_weight", "selected_columns"),
        help="Excel layout (default: auto-detect from filename).",
    )
    parser.add_argument(
        "--sheet_name",
        default=None,
        help=(
            "Sheet to compare. Default: aggregated for full_weight; all strategy "
            "sheets for selected_columns."
        ),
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
        help="Optional output Excel path (default: compare_*_vs_<prefix>_<model>.xlsx).",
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


def build_comparison(
    excel_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    model: str,
    benchmark_prefix: str,
    required_excel_columns: tuple[str, ...],
    metric_excel_cols: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    excel_work = excel_df[list(required_excel_columns)].copy()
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
        ex_col, bn_col = metric_excel_cols[metric], metric_bench_cols[metric]
        matched[f"excel_{ex_col}"] = pd.to_numeric(matched[ex_col], errors="coerce")
        matched[f"bench__{bn_col}"] = pd.to_numeric(matched[bn_col], errors="coerce")

    keep = np.ones(len(matched), dtype=bool)
    for metric in METRICS:
        ex_col, bn_col = metric_excel_cols[metric], metric_bench_cols[metric]
        keep &= matched[f"excel_{ex_col}"].notna() & matched[f"bench__{bn_col}"].notna()

    skipped = int((~keep).sum())
    matched = matched[keep].copy()

    for metric in METRICS:
        ex_col = f"excel_{metric_excel_cols[metric]}"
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
                f"excel_{metric_excel_cols[metric]}",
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
    sheet_name: str | None = None,
) -> None:
    title = (
        f"=== Comparison Summary ({sheet_name}) ==="
        if sheet_name
        else "=== Comparison Summary ==="
    )
    print(title)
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


class CustomArgs:
    excel_path = "scripts/inferences/log_20260602_llmfe_datasets/log_20260602_haztvl6c/selected_columns_XGBoost_PPO.xlsx"
    benchmark_csv = "other_work/llmfe/llmfe_benchmark_all_combined.csv"
    excel_kind = "auto"
    model = "auto"
    benchmark_prefix = "auto"
    output_xlsx = None
    sheet_name = None


def main() -> None:
    args = parse_args()
    # args = CustomArgs()
    excel_path = Path(args.excel_path).expanduser().resolve()
    benchmark_path = Path(args.benchmark_csv).expanduser().resolve()

    if args.excel_kind == "auto":
        name_lower = excel_path.name.lower()
        if "selected_columns" in name_lower:
            excel_kind = "selected_columns"
        elif "auc_analysis" in name_lower:
            excel_kind = "full_weight"
        else:
            raise ValueError(
                "Could not auto-detect --excel_kind from filename. "
                "Use --excel_kind full_weight or selected_columns."
            )
    else:
        excel_kind = args.excel_kind

    profile = EXCEL_PROFILES.get(excel_kind)
    if profile is None:
        raise ValueError(f"Unknown excel_kind: {excel_kind}")
    print(f"Excel kind: {excel_kind}")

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

    if profile.kind == "full_weight":
        sheets_to_compare = [
            resolve_sheet_name(excel_path, args.sheet_name or "aggregated")
        ]
    else:
        by_lower = {s.lower(): s for s in pd.ExcelFile(excel_path).sheet_names}
        strategy_sheets = [
            by_lower[n.lower()] for n in STRATEGY_SHEETS if n.lower() in by_lower
        ]
        if not strategy_sheets:
            raise ValueError(
                f"No strategy sheets in {excel_path}. Expected: {STRATEGY_SHEETS}"
            )

        if args.sheet_name:
            sheets_to_compare = [resolve_sheet_name(excel_path, args.sheet_name)]
        else:
            sheets_to_compare = strategy_sheets

    multi_sheet = len(sheets_to_compare) > 1
    comparison_sheets: dict[str, pd.DataFrame] = {}
    # normalized_dataset -> {sheet_name: mean_best_inner_cv_auc}
    inner_cv_by_dataset: dict[str, dict[str, float]] = {}

    for sheet in sheets_to_compare:
        if multi_sheet:
            print(f"\n--- Sheet: {sheet} ---")
        resolved = resolve_sheet_name(excel_path, sheet)
        excel_df = pd.read_excel(excel_path, sheet_name=resolved)
        assert_columns(excel_df, profile.required_columns, f"Excel sheet '{resolved}'")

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
            profile.required_columns,
            profile.metric_columns,
        )
        comparison_sheets[resolved] = result_df
        print_summary(counts, result_df, resolved if multi_sheet else None)

    best_inner_cv_strategy: dict[str, str] = {
        nd: max(strat_aucs, key=strat_aucs.__getitem__)
        for nd, strat_aucs in inner_cv_by_dataset.items()
        if strat_aucs
    }

    output_xlsx = (
        Path(args.output_xlsx).expanduser().resolve()
        if args.output_xlsx
        else excel_path.parent
        / f"{profile.output_stem}_vs_{benchmark_prefix}_{model}.xlsx"
    )
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        for name, df in comparison_sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)

    print(
        f"\nSaved comparison Excel ({len(comparison_sheets)} sheet(s)): {output_xlsx}"
    )

    if multi_sheet and comparison_sheets:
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


if __name__ == "__main__":
    main()
