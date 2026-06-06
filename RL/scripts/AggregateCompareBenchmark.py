"""
Build and append an AggregatedComparison sheet on compare_* Excel workbooks.

One row per strategy with win counts and mean improvements vs the benchmark.

Examples:
  python3 RL/scripts/AggregateCompareBenchmark.py \\
    --excel_path .../compare_selected_vs_mafese_xgb.xlsx

  python3 RL/scripts/AggregateCompareBenchmark.py \\
    --excel_regex 'compare_selected_vs_.*\\.xlsx$' \\
    --root scripts/inferences

  # Per-dataset summary (size, baseline AUC, strategy AUCs, paper AUC):
  python3 RL/scripts/AggregateCompareBenchmark.py --summary \\
    --excel_regex 'compare_selected_vs_.*\\.xlsx$' --root scripts/inferences
  # writes summary_<model>_<prefix>.xlsx next to each compare workbook
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("auc", "accuracy", "f1")
BENCHMARK_PREFIXES = ("openfe", "mafese", "llmfe")
AGGREGATED_SHEET_NAME = "AggregatedComparison"
STRATEGY_SHEET_SUBSTR = "strategy"
REQUIRED_COLS = tuple(
    [f"delta_{m}" for m in METRICS]
    + [f"relative_delta_{m}_pct" for m in METRICS]
    + ["winner_count_excel", "avg_relative_delta_pct"]
)

# Summary report: which strategy sheets and metric to compare per dataset.
SUMMARY_STRATEGIES = (
    "Strategy3_TopKEnsemble",
    "Strategy4_LRStacking",
    "Strategy5_NNLSWeightedEnsemble",
    "MeanOfStrategies",
)
SUMMARY_METRIC = "auc"
SUMMARY_SHEET_NAME = "Summary"


def detect_model(path: Path) -> str:
    name = path.name.lower()
    m = re.search(r"_vs_(?:openfe|mafese|llmfe)_(xgb|rf)\.xlsx$", name)
    if m:
        return m.group(1)
    if any(t in name for t in ("xgboost", "xgb")) and not any(
        t in name for t in ("randomforest", "random_forest", "rf")
    ):
        return "xgb"
    if any(t in name for t in ("randomforest", "random_forest", "rf")) and not any(
        t in name for t in ("xgboost", "xgb")
    ):
        return "rf"
    raise ValueError("Could not detect model; use --model xgb or rf.")


def detect_prefix_and_model(
    path: Path, sample: pd.DataFrame, model_arg: str, prefix_arg: str
) -> tuple[str, str]:
    model = detect_model(path) if model_arg == "auto" else model_arg
    if model not in ("xgb", "rf"):
        raise ValueError(f"Invalid --model: {model}")

    if prefix_arg != "auto":
        if prefix_arg not in BENCHMARK_PREFIXES:
            raise ValueError(f"Invalid --benchmark_prefix: {prefix_arg}")
        return prefix_arg, model

    m = re.search(r"_vs_(openfe|mafese|llmfe)_(?:xgb|rf)\.xlsx$", path.name, re.I)
    if m:
        return m.group(1).lower(), model

    for col in sample.columns:
        lower = str(col).lower()
        for prefix in BENCHMARK_PREFIXES:
            for mdl in ("xgb", "rf"):
                if lower == f"{prefix}_{mdl}_auc":
                    return prefix, mdl if model_arg == "auto" else model

    raise ValueError("Could not detect benchmark prefix; use --benchmark_prefix.")


def is_strategy_sheet_name(name: str) -> bool:
    lower = name.lower()
    if lower == AGGREGATED_SHEET_NAME.lower():
        return False
    if lower in {s.lower() for s in SUMMARY_STRATEGIES}:
        return True
    return STRATEGY_SHEET_SUBSTR in lower


def load_strategy_sheets(path: Path) -> dict[str, pd.DataFrame]:
    """Load sheets whose names contain 'Strategy' (case-insensitive)."""
    out: dict[str, pd.DataFrame] = {}
    for sheet in sorted(pd.ExcelFile(path).sheet_names):
        if not is_strategy_sheet_name(sheet):
            continue
        df = pd.read_excel(path, sheet_name=sheet)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Sheet '{sheet}' missing columns: {missing}")
        out[sheet] = dedupe_normalized_rows(df, "excel_dataset_name")
    if not out:
        raise ValueError(
            f"No strategy sheets in {path} (expected sheet names containing "
            f"'{STRATEGY_SHEET_SUBSTR}')"
        )
    return out


def _best_label(values: dict[str, float]) -> str:
    """Metric name with the highest value; ties joined with '/'."""
    if not values or all(np.isnan(v) for v in values.values()):
        return ""
    max_v = max(v for v in values.values() if not np.isnan(v))
    winners = [k for k, v in values.items() if not np.isnan(v) and v == max_v]
    return "/".join(winners)


def build_aggregated_comparison(
    sheets: dict[str, pd.DataFrame],
    benchmark_prefix: str,
    model: str,
    best_inner_cv_strategy: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One row per strategy: wins per metric, means, best metric, ranks."""
    rows: list[dict] = []

    for strategy, df in sheets.items():
        n = len(df)
        wins: dict[str, int] = {}
        mean_rre_by_metric: dict[str, float] = {}

        for metric in METRICS:
            delta = pd.to_numeric(df[f"delta_{metric}"], errors="coerce")
            rel = pd.to_numeric(df[f"relative_delta_{metric}_pct"], errors="coerce")
            wins[metric] = int((delta > 0).sum())
            mean_rre_by_metric[metric] = float(rel.mean())

        total_metric_wins = sum(wins.values())
        row = {
            "strategy": strategy,
            "benchmark": benchmark_prefix,
            "model": model,
            "dataset_count": n,
            "wins_auc": wins["auc"],
            "wins_accuracy": wins["accuracy"],
            "wins_f1": wins["f1"],
            "total_metric_wins": total_metric_wins,
            "win_rate_pct": total_metric_wins / (n * len(METRICS)) * 100
            if n
            else np.nan,
            "mean_rre_pct": float(
                pd.to_numeric(df["avg_relative_delta_pct"], errors="coerce").mean()
            ),
            "best_metric_by_wins": _best_label({m: float(wins[m]) for m in METRICS}),
            "best_metric_by_rre": _best_label(mean_rre_by_metric),
        }
        rows.append(row)

    result = pd.DataFrame(rows)
    result["rank_by_wins"] = (
        result["total_metric_wins"].rank(method="min", ascending=False).astype(int)
    )
    result["rank_by_rre"] = (
        result["mean_rre_pct"].rank(method="min", ascending=False).astype(int)
    )
    result = result.sort_values(
        ["rank_by_wins", "rank_by_rre"], ascending=[True, True]
    ).reset_index(drop=True)

    if best_inner_cv_strategy:
        counts: dict[str, int] = {s: 0 for s in sheets}
        for winning_strategy in best_inner_cv_strategy.values():
            if winning_strategy in counts:
                counts[winning_strategy] += 1
        result["count_best_inner_cv_auc"] = result["strategy"].map(counts).fillna(0).astype(int)

    num = result.select_dtypes(include=[np.number]).columns
    result[num] = result[num].round(4)
    return result


def append_aggregated_sheet(path: Path, summary: pd.DataFrame) -> None:
    with pd.ExcelWriter(
        path, engine="openpyxl", mode="a", if_sheet_exists="replace"
    ) as writer:
        summary.to_excel(writer, sheet_name=AGGREGATED_SHEET_NAME[:31], index=False)


def aggregate_workbook(
    path: Path,
    *,
    model: str = "auto",
    benchmark_prefix: str = "auto",
    sheets: dict[str, pd.DataFrame] | None = None,
    best_inner_cv_strategy: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load sheets (if needed), build summary, append to workbook. Returns summary df."""
    path = path.expanduser().resolve()
    loaded = sheets if sheets is not None else load_strategy_sheets(path)
    if len(loaded) < 2:
        raise ValueError(f"Need at least 2 strategy sheets; got {len(loaded)}")
    prefix, mdl = detect_prefix_and_model(
        path, next(iter(loaded.values())), model, benchmark_prefix
    )
    summary = build_aggregated_comparison(loaded, prefix, mdl, best_inner_cv_strategy)
    append_aggregated_sheet(path, summary)
    return summary


def _normalize_dataset(name: object) -> str:
    """Match CompareFullWeightToBenchmark.normalize_dataset_name."""
    if pd.isna(name):
        return ""
    return re.sub(r"[\s\-_]+", "", str(name).strip().lower())


def dedupe_normalized_rows(df: pd.DataFrame, name_col: str) -> pd.DataFrame:
    """Keep one row per normalized_dataset (stable sort by name_col, then first)."""
    return (
        df.sort_values(name_col, kind="stable")
        .drop_duplicates(subset=["normalized_dataset"], keep="first")
        .reset_index(drop=True)
    )


def load_dataset_meta(compare_path: Path) -> dict[str, dict]:
    """
    Pull per-dataset (num_rows, num_cols, baseline_auc) from the sibling
    auc_analysis_*_combined.xlsx (Sheet1). Keyed by normalized dataset name.
    Returns {} if no such file / sheet is found.
    """
    folder = compare_path.parent
    candidates = [
        p
        for p in sorted(folder.glob("auc_analysis_*_combined.xlsx"))
        if "names" not in p.name.lower()
    ]
    if not candidates:
        return {}

    for src in candidates:
        try:
            df = pd.read_excel(src, sheet_name="Sheet1")
        except Exception:
            continue
        if "dataset_name" not in df.columns:
            continue
        meta: dict[str, dict] = {}
        for _, r in df.iterrows():
            key = _normalize_dataset(r["dataset_name"])
            if not key or key in meta:
                continue
            meta[key] = {
                "num_rows": r.get("num_rows"),
                "num_cols": r.get("num_original_columns"),
                "baseline_auc": r.get("initial_auc"),
            }
        if meta:
            return meta
    return {}


def load_best_inner_cv_strategy(compare_path: Path) -> dict[str, str]:
    """
    Find the sibling selected_columns_*.xlsx, read mean_best_inner_cv_auc from
    every strategy sheet, and return {normalized_dataset: strategy_with_highest_value}.
    Returns {} if no such file is found or the column is absent.
    """
    folder = compare_path.parent
    candidates = sorted(folder.glob("selected_columns_*.xlsx"))
    if not candidates:
        return {}

    src = candidates[0]
    try:
        xf = pd.ExcelFile(src)
    except Exception:
        return {}

    inner_cv: dict[str, dict[str, float]] = {}
    for sheet in xf.sheet_names:
        if "strategy" not in sheet.lower():
            continue
        try:
            df = pd.read_excel(src, sheet_name=sheet)
        except Exception:
            continue
        if "mean_best_inner_cv_auc" not in df.columns or "dataset_name" not in df.columns:
            continue
        for _, row in df.iterrows():
            nd = _normalize_dataset(row["dataset_name"])
            val = row["mean_best_inner_cv_auc"]
            if nd and pd.notna(val):
                inner_cv.setdefault(nd, {})[sheet] = float(val)

    return {
        nd: max(strat_aucs, key=strat_aucs.__getitem__)
        for nd, strat_aucs in inner_cv.items()
        if strat_aucs
    }


def build_summary(
    sheets: dict[str, pd.DataFrame],
    benchmark_prefix: str,
    model: str,
    meta: dict[str, dict],
    best_inner_cv_strategy: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    One row per dataset: size + baseline AUC + per-strategy AUC + paper AUC.

    Strategy AUC comes from ``excel_mean_test_{metric}``; paper AUC from
    ``{prefix}_{model}_{metric}``. Datasets are matched across strategy sheets
    by normalized name; size/baseline are enriched from ``meta``.
    """
    metric_col = f"excel_mean_test_{SUMMARY_METRIC}"
    bench_col = f"{benchmark_prefix}_{model}_{SUMMARY_METRIC}"
    paper_col = f"{benchmark_prefix}_{SUMMARY_METRIC}"

    chosen = {s: sheets[s] for s in SUMMARY_STRATEGIES if s in sheets}
    if not chosen:
        raise ValueError(
            f"None of the summary strategies present: {SUMMARY_STRATEGIES}"
        )

    records: dict[str, dict] = {}
    order: list[str] = []
    for sheet_name, df in chosen.items():
        strat_col = f"{sheet_name}_{SUMMARY_METRIC}"
        for _, r in df.iterrows():
            key = (
                r["normalized_dataset"]
                if "normalized_dataset" in df.columns
                else _normalize_dataset(r.get("excel_dataset_name"))
            )
            if key not in records:
                records[key] = {"dataset": r.get("excel_dataset_name")}
                order.append(key)
            rec = records[key]
            rec[strat_col] = r.get(metric_col)
            if paper_col not in rec and bench_col in df.columns:
                rec[paper_col] = r.get(bench_col)

    rows: list[dict] = []
    for key in order:
        rec = records[key]
        m = meta.get(key, {})
        row = {
            "dataset": rec.get("dataset"),
            "num_cols": m.get("num_cols"),
            "num_rows": m.get("num_rows"),
            "baseline_auc": m.get("baseline_auc"),
        }
        for sheet_name in chosen:
            row[f"{sheet_name}_{SUMMARY_METRIC}"] = rec.get(
                f"{sheet_name}_{SUMMARY_METRIC}"
            )
        row[paper_col] = rec.get(paper_col)
        if best_inner_cv_strategy is not None:
            row["best_inner_cv_auc_strategy"] = best_inner_cv_strategy.get(key)
        rows.append(row)

    result = pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)
    num = result.select_dtypes(include=[np.number]).columns
    result[num] = result[num].round(4)
    return result


def write_summary_workbook(out_path: Path, summary: pd.DataFrame) -> None:
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name=SUMMARY_SHEET_NAME[:31], index=False)


def summarize_workbook(
    path: Path,
    *,
    model: str = "auto",
    benchmark_prefix: str = "auto",
) -> Path:
    """Build summary_<model>_<prefix>.xlsx next to ``path``. Returns its path."""
    path = path.expanduser().resolve()
    sheets = load_strategy_sheets(path)
    prefix, mdl = detect_prefix_and_model(
        path, next(iter(sheets.values())), model, benchmark_prefix
    )
    meta = load_dataset_meta(path)
    best_inner_cv = load_best_inner_cv_strategy(path)
    summary = build_summary(sheets, prefix, mdl, meta, best_inner_cv or None)
    out_path = path.parent / f"summary_{mdl}_{prefix}.xlsx"
    write_summary_workbook(out_path, summary)
    return out_path


def find_workbooks(regex: str, root: Path) -> list[Path]:
    """Return sorted .xlsx paths under ``root`` whose name matches ``regex``."""
    pat = re.compile(regex)
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"--root is not a directory: {root}")
    matches = [p.resolve() for p in root.rglob("*.xlsx") if pat.search(p.name)]
    return sorted(set(matches))


def resolve_workbook_paths(args: argparse.Namespace) -> list[Path]:
    if args.excel_path:
        path = Path(args.excel_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return [path]
    return find_workbooks(args.excel_regex, Path(args.root))


def process_workbook(
    path: Path,
    *,
    model: str,
    benchmark_prefix: str,
    summary: bool = False,
) -> bool:
    """Aggregate (or summarize) one compare workbook. Returns True on success."""
    try:
        sheets = load_strategy_sheets(path)
        prefix, mdl = detect_prefix_and_model(
            path, next(iter(sheets.values())), model, benchmark_prefix
        )
        print(
            f"\n--- {path.name} ---\n"
            f"  {len(sheets)} strategy sheet(s), benchmark={prefix}, model={mdl}"
        )

        if summary:
            meta = load_dataset_meta(path)
            if not meta:
                print(
                    "  WARN: no auc_analysis_*_combined.xlsx found; "
                    "num_cols/num_rows/baseline_auc will be blank"
                )
            best_inner_cv = load_best_inner_cv_strategy(path)
            if not best_inner_cv:
                print(
                    "  WARN: no selected_columns_*.xlsx found or "
                    "mean_best_inner_cv_auc absent; best_inner_cv_auc_strategy will be blank"
                )
            summary_df = build_summary(sheets, prefix, mdl, meta, best_inner_cv or None)
            out_path = path.parent / f"summary_{mdl}_{prefix}.xlsx"
            write_summary_workbook(out_path, summary_df)
            print(f"  Wrote {len(summary_df)} dataset row(s) to {out_path.name}")
            return True

        agg = build_aggregated_comparison(sheets, prefix, mdl)
        append_aggregated_sheet(path, agg)
        best_wins = agg.loc[agg["rank_by_wins"] == 1, "strategy"].iloc[0]
        best_rre = agg.loc[agg["rank_by_rre"] == 1, "strategy"].iloc[0]
        print(f"  Best by wins (total_metric_wins): {best_wins}")
        print(f"  Best by RRE (mean_rre_pct): {best_rre}")
        print(f"  Appended '{AGGREGATED_SHEET_NAME}'")
        return True
    except Exception as ex:
        print(f"  ERROR: {ex}")
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Append AggregatedComparison to compare Excel workbook(s)."
    )
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--excel_path",
        help="Single compare_*_vs_* workbook path.",
    )
    target.add_argument(
        "--excel_regex",
        help=(
            "Regex matched against each .xlsx file name under --root "
            "(e.g. 'compare_selected_vs_.*\\\\.xlsx$')."
        ),
    )
    p.add_argument(
        "--root",
        default=".",
        help="Directory tree to search when using --excel_regex (default: cwd).",
    )
    p.add_argument("--model", default="auto", choices=("auto", "xgb", "rf"))
    p.add_argument(
        "--benchmark_prefix", default="auto", choices=("auto", *BENCHMARK_PREFIXES)
    )
    p.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Write summary_<model>_<prefix>.xlsx (one row per dataset: size, "
            f"baseline AUC, {SUMMARY_METRIC} for {', '.join(SUMMARY_STRATEGIES)} "
            "and the paper) instead of appending AggregatedComparison."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # For custom/dev testing, specify args directly here:
    class CustomArgs:
        excel_path = "scripts/inferences/log_20260602_llmfe_rf_datasets/log_20260603_pi586ga3/compare_selected_vs_llmfe_rf.xlsx"    # Example path
        excel_regex = None                                  # Or a regex string if desired
        root = "scripts/inferences"                                           # Directory to search
        model = "auto"                                       # "auto", "xgb", or "rf"
        benchmark_prefix = "auto"                            # "auto", "openfe", "mafese", "llmfe"
        summary = True                                      # True to write summary, else append
    # args = CustomArgs()

    paths = resolve_workbook_paths(args)

    if args.excel_regex:
        print(
            f"Found {len(paths)} workbook(s) matching /{args.excel_regex}/ "
            f"under {Path(args.root).resolve()}"
        )
    if not paths:
        print("No workbooks to process.")
        return

    ok = 0
    for path in paths:
        if process_workbook(
            path,
            model=args.model,
            benchmark_prefix=args.benchmark_prefix,
            summary=args.summary,
        ):
            ok += 1

    print(f"\nDone: {ok}/{len(paths)} workbook(s) updated.")


if __name__ == "__main__":
    main()
