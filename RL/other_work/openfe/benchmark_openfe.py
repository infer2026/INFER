"""
OpenFE benchmark aligned with RL/scripts/AnalyzePklAuc.py dataset loading and metrics.

Loads the same Dataset objects as AnalyzePklAuc (fold list files under RL/scripts/kfolds/...,
paths relative to the RL/ directory). For each dataset: 5-fold stratified CV (random_state=42),
mean AUC / accuracy / weighted F1 via EvaluationInfo (binary classification only).

Baseline: original feature columns with RandomForest and XGBoost (ClassifierFactory).

OpenFE (per CV fold, no leakage; see https://openfe-document.readthedocs.io/en/latest/):
  - Once per dataset, assert the loaded ``df`` has no nulls in feature or target columns (CV
    splits are subsets, so the same guarantee holds for every fold).
  - ``OpenFE().fit(data=train_X, label=train_y_df, task='classification', ...)`` on the train
    fold only; ``transform(train_X, test_X, features, n_jobs)`` augments both sets with the
    same generated features (required because some operators are global across train+test).
  - Pass discrete column names as ``categorical_features`` so they match the Dataset metadata.
  - Evaluate with the same classifiers as the baseline.

Official library: https://github.com/IIIS-Li-Group/OpenFE

Run from repository root (EKpy) with PYTHONPATH set so package imports resolve::

    cd /path/to/EKpy
    PYTHONPATH=. RL/other_work/openfe/.venv314t/bin/python RL/other_work/openfe/benchmark_openfe.py \\
        --output RL/other_work/openfe/openfe_benchmark_results.csv

Parallel datasets (separate processes; avoids ``os.chdir`` races and works on 3.14t)::

    PYTHONPATH=. .../benchmark_openfe.py --dataset-workers 4 --openfe-n-jobs 1 ...

Python: **3.14 free-threaded** works with the pinned stack (see ``requirements-benchmark.txt``).
Fallback: ``uv venv --python 3.12 .venv312``.

Note: ``openfe.utils.transform`` writes ``./openfe_tmp_data.feather`` in the process CWD and uses
``ProcessPoolExecutor``; each CV fold runs ``os.chdir`` into a private temp directory so paths
do not clash. ``OpenFE.fit`` uses ``tmp_save_path`` (unique per fold, absolute path).

OpenFE represents discovered features as formula strings parsed by ``openfe.utils.formula_to_tree``,
which treats ``-``, ``+``, ``*``, ``/``, parentheses, and commas as syntax. Dataset columns whose
names contain those characters (e.g. ``NumberOfTime30-59DaysPastDueNotWorse``) are misparsed as
expressions, so ``transform`` workers call ``read_feather(..., columns=...)`` with non-existent
field names (``ArrowInvalid: Field named ... is not found``). The benchmark renames all feature
columns to ``__openfe_x{i}`` for ``fit``/``transform`` only, then restores original names.

OpenFE sometimes emits pandas ``category`` columns backed by floats; XGBoost's categorical DataFrame
path rejects those, so we convert them to plain numeric (or string) before ``ClassifierFactory``.

Prerequisites:
  - ``fold_1_train.txt`` and ``fold_1_test.txt`` under the kfold directory (default
    ``scripts/kfolds/82_datasets/`` relative to RL/), same as ``benchmark_autofeat.py``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from openfe import OpenFE
from openfe.utils import transform
from sklearn.model_selection import StratifiedKFold

from Data.Dataset import Dataset
from Evaluation.Classifiers.Classifier import ClassifierFactory
from RL.DatasetUtils import get_datasets_from_file
from Utils.Logger import Logger

MetricsTriple = Tuple[float, float, float]


def _silence_lightgbm_console() -> None:
    """
    OpenFE trains many small LightGBM models; the C++ core logs lines like
    ``[LightGBM] [Warning] No further splits...`` via ``register_logger``'s info callback.
    Replace the global LightGBM logger with no-ops for this benchmark process.
    """

    class _SilentLightGBMLogger:
        __slots__ = ()

        def info(self, msg: str) -> None:
            pass

        def warning(self, msg: str) -> None:
            pass

    lgb.register_logger(_SilentLightGBMLogger())


_silence_lightgbm_console()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _rl_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_original_datasets_from_kfold(
    rl_dir: Path, kfold_dir_relative: str
) -> Dict[str, Dataset]:
    """
    Same pattern as AnalyzePklAuc._get_original_datasets_from_kfold: union of datasets listed
    in fold_1_train.txt and fold_1_test.txt. Paths inside those files are relative to rl_dir.
    """
    kfold_dir_relative = kfold_dir_relative.strip().strip("/")
    fold_names = ("fold_1_train.txt", "fold_1_test.txt")
    datasets: Dict[str, Dataset] = {}
    old = os.getcwd()
    try:
        os.chdir(rl_dir)
        for name in fold_names:
            rel = f"{kfold_dir_relative}/{name}"
            p = Path(rel)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing fold list (cwd must resolve paths under RL/). Expected file: "
                    f"{(rl_dir / rel).resolve()}"
                )
            for d in get_datasets_from_file(rel):
                datasets[d.name] = d
    finally:
        os.chdir(old)
    return datasets


def assert_no_nulls(df: pd.DataFrame, context: str) -> None:
    """Fail fast if any cell is null/NA (used once per dataset after load)."""
    if df.isna().any().any():
        null_cols = df.columns[df.isna().any()].tolist()
        raise AssertionError(f"{context}: null values in columns {null_cols}")


def ensure_target_last(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c != target_column]
    cols.append(target_column)
    return df[cols].reset_index(drop=True)


def _openfe_column_rename_maps(
    feature_columns: List[str],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Map original feature names to tokens that cannot be misparsed as formula operators
    (see module docstring).
    """
    orig_to_safe = {c: f"__openfe_x{i}" for i, c in enumerate(feature_columns)}
    safe_to_orig = {v: k for k, v in orig_to_safe.items()}
    return orig_to_safe, safe_to_orig


def _restore_openfe_original_column_names(
    df: pd.DataFrame, safe_to_orig: Dict[str, str]
) -> pd.DataFrame:
    """Restore ``__openfe_x*`` to dataset names; leave ``autoFE_f_*`` columns unchanged."""
    to_rename = {s: o for s, o in safe_to_orig.items() if s in df.columns}
    return df.rename(columns=to_rename) if to_rename else df


def demote_float_categories_for_xgboost(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_column: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    OpenFE's transform() marks some derived columns as pandas ``category`` with float codes;
    XGBoost (enable_categorical) rejects float-backed categorical columns. Convert those to plain
    numeric (or string if non-numeric).
    """
    tr = train_df.copy()
    te = test_df.copy()
    for col in tr.columns:
        if col == target_column:
            continue
        if isinstance(tr[col].dtype, pd.CategoricalDtype):
            num_tr = pd.to_numeric(tr[col], errors="coerce")
            num_te = pd.to_numeric(te[col], errors="coerce")
            if num_tr.notna().any():
                tr[col] = num_tr
                te[col] = num_te
            else:
                tr[col] = tr[col].astype(str)
                te[col] = te[col].astype(str)
    return tr, te


def stratified_cv_metrics(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    classifier_name: str,
    random_state: int,
    classifier_n_jobs: Optional[int] = None,
) -> MetricsTriple:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_scores: List[float] = []
    acc_scores: List[float] = []
    f1_scores: List[float] = []
    selected = feature_columns + [target_column]
    subset = df[selected].copy()

    for train_idx, test_idx in skf.split(subset, subset[target_column]):
        train_df = subset.iloc[train_idx].copy()
        test_df = subset.iloc[test_idx].copy()
        clf = ClassifierFactory.create(classifier_name, n_jobs=classifier_n_jobs)
        clf.buildClassifier(train_df)
        info = clf.evaluateClassifier(test_df)
        auc_scores.append(info.get_roc_auc_score())
        acc_scores.append(info.get_accuracy_score())
        f1_scores.append(info.get_f1_score())

    return (
        float(np.mean(auc_scores)),
        float(np.mean(acc_scores)),
        float(np.mean(f1_scores)),
    )


def openfe_stratified_cv_both_classifiers(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    discrete_feature_names: List[str],
    random_state: int,
    openfe_n_jobs: int,
    openfe_n_data_blocks: int,
    openfe_verbose: bool,
    classifier_n_jobs: Optional[int] = None,
) -> Tuple[MetricsTriple, MetricsTriple, float, str, str]:
    """
    Fit OpenFE per CV fold; evaluate RF and XGBoost on original + generated features.
    Returns (metrics_rf, metrics_xgb, mean_n_features_after, fold_errors_concat, last_err).
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_rf: List[float] = []
    acc_rf: List[float] = []
    f1_rf: List[float] = []
    auc_xgb: List[float] = []
    acc_xgb: List[float] = []
    f1_xgb: List[float] = []
    n_feat_counts: List[int] = []
    fold_errs: List[str] = []
    last_err = ""

    selected = feature_columns + [target_column]
    subset = df[selected].copy()
    cat_cols = [c for c in discrete_feature_names if c in feature_columns]
    orig_to_safe, safe_to_orig = _openfe_column_rename_maps(feature_columns)
    cat_cols_ofe = [orig_to_safe[c] for c in cat_cols]

    for fold_idx, (train_idx, test_idx) in enumerate(
        skf.split(subset, subset[target_column])
    ):
        X_train = subset.iloc[train_idx][feature_columns].copy()
        y_train = subset.iloc[train_idx][target_column]
        X_test = subset.iloc[test_idx][feature_columns].copy()
        y_test = subset.iloc[test_idx][target_column]

        X_tr = X_train.reset_index(drop=True)
        X_te = X_test.reset_index(drop=True)
        X_tr_ofe = X_tr.rename(columns=orig_to_safe)
        X_te_ofe = X_te.rename(columns=orig_to_safe)
        y_tr_series = y_train.reset_index(drop=True)
        y_te_series = y_test.reset_index(drop=True)
        label_df = pd.DataFrame({"__openfe_y__": y_tr_series.values}, index=X_tr_ofe.index)

        tmpdir = Path(tempfile.mkdtemp(prefix="openfe_bench_"))
        fit_feather = (tmpdir / "openfe_fit_data.feather").resolve()

        try:
            ofe = OpenFE()
            features = ofe.fit(
                data=X_tr_ofe,
                label=label_df,
                task="classification",
                categorical_features=cat_cols_ofe if cat_cols_ofe else None,
                tmp_save_path=str(fit_feather),
                n_jobs=openfe_n_jobs,
                n_data_blocks=openfe_n_data_blocks,
                seed=random_state + fold_idx,
                verbose=openfe_verbose,
            )
            old_cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                train_x2, test_x2 = transform(X_tr_ofe, X_te_ofe, features, openfe_n_jobs)
            finally:
                os.chdir(old_cwd)
            train_x2 = _restore_openfe_original_column_names(train_x2, safe_to_orig)
            test_x2 = _restore_openfe_original_column_names(test_x2, safe_to_orig)
        except Exception as e:
            last_err = f"fold {fold_idx} openfe: {e!r}"
            fold_errs.append(last_err)
            Logger.Warn(f"OpenFE fold {fold_idx} failed: {e}")
            continue
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        train_x2 = train_x2.reset_index(drop=True)
        test_x2 = test_x2.reset_index(drop=True)

        train_df = train_x2.copy()
        train_df[target_column] = y_tr_series.values
        test_df = test_x2.copy()
        test_df[target_column] = y_te_series.values

        train_df, test_df = demote_float_categories_for_xgboost(
            train_df, test_df, target_column
        )
        train_df = ensure_target_last(train_df, target_column)
        test_df = ensure_target_last(test_df, target_column)

        n_feat_counts.append(train_df.shape[1] - 1)

        for clf_name, auc_l, acc_l, f1_l in (
            ("RandomForest", auc_rf, acc_rf, f1_rf),
            ("XGBoost", auc_xgb, acc_xgb, f1_xgb),
        ):
            try:
                clf = ClassifierFactory.create(clf_name, n_jobs=classifier_n_jobs)
                clf.buildClassifier(train_df)
                info = clf.evaluateClassifier(test_df)
                auc_l.append(info.get_roc_auc_score())
                acc_l.append(info.get_accuracy_score())
                f1_l.append(info.get_f1_score())
            except Exception as e:
                last_err = f"fold {fold_idx} {clf_name}: {e!r}"
                fold_errs.append(last_err)
                Logger.Warn(f"{clf_name} after OpenFE fold {fold_idx}: {e}")
                auc_l.append(float("nan"))
                acc_l.append(float("nan"))
                f1_l.append(float("nan"))

    def _mean_triple(a: List[float], b: List[float], c: List[float]) -> MetricsTriple:
        if not a or all(np.isnan(x) for x in a):
            return (float("nan"), float("nan"), float("nan"))
        return (float(np.nanmean(a)), float(np.nanmean(b)), float(np.nanmean(c)))

    err_summary = "; ".join(fold_errs) if fold_errs else ""

    if not n_feat_counts:
        nan = (float("nan"), float("nan"), float("nan"))
        return nan, nan, float("nan"), err_summary, last_err or "all folds failed"

    return (
        _mean_triple(auc_rf, acc_rf, f1_rf),
        _mean_triple(auc_xgb, acc_xgb, f1_xgb),
        float(np.mean(n_feat_counts)),
        err_summary,
        "",
    )


def run_single_dataset(
    name: str,
    df: pd.DataFrame,
    features: List[str],
    discrete: List[str],
    target: str,
    random_state: int,
    openfe_n_jobs: int,
    openfe_n_data_blocks: int,
    openfe_verbose: bool,
) -> dict:
    """
    Baseline + OpenFE benchmark for one dataset (binary, no-null caller guarantee).
    Used by the main loop and by ``dataset_worker.pool_entry`` in child processes.
    """
    Logger.Log(
        f"Dataset {name}: rows={len(df)} features={len(features)} target={target!r}"
    )
    brf = stratified_cv_metrics(
        df,
        features,
        target,
        "RandomForest",
        random_state,
        classifier_n_jobs=None,
    )
    bxgb = stratified_cv_metrics(
        df, features, target, "XGBoost", random_state, classifier_n_jobs=None
    )
    orf, oxgb, nfeat_o, fold_errs, err_o = openfe_stratified_cv_both_classifiers(
        df,
        features,
        target,
        discrete,
        random_state,
        openfe_n_jobs,
        openfe_n_data_blocks,
        openfe_verbose,
        classifier_n_jobs=None,
    )
    return {
        "dataset_name": name,
        "n_rows": len(df),
        "n_original_features": len(features),
        "baseline_rf_auc": brf[0],
        "baseline_rf_accuracy": brf[1],
        "baseline_rf_f1": brf[2],
        "baseline_xgb_auc": bxgb[0],
        "baseline_xgb_accuracy": bxgb[1],
        "baseline_xgb_f1": bxgb[2],
        "openfe_rf_auc": orf[0],
        "openfe_rf_accuracy": orf[1],
        "openfe_rf_f1": orf[2],
        "openfe_xgb_auc": oxgb[0],
        "openfe_xgb_accuracy": oxgb[1],
        "openfe_xgb_f1": oxgb[2],
        "openfe_mean_n_features": nfeat_o,
        "openfe_fold_errors": fold_errs,
        "openfe_error": err_o,
    }


def _ensure_openfe_dir_on_path() -> Path:
    """
    So ``import dataset_worker`` resolves and ``ProcessPoolExecutor`` can pickle
    ``dataset_worker.pool_entry`` (must be a real importable module name, not a synthetic
    ``importlib`` name like ``openfe_dataset_worker``).
    """
    d = Path(__file__).resolve().parent
    ds = str(d)
    if ds not in sys.path:
        sys.path.insert(0, ds)
    # Spawn / forkserver children may not inherit sys.path; they read PYTHONPATH.
    pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    if ds not in parts:
        os.environ["PYTHONPATH"] = ds if not pp else ds + os.pathsep + pp
    return d


def _load_dataset_worker_module():
    """Load picklable ``dataset_worker`` (sibling ``dataset_worker.py``)."""
    _ensure_openfe_dir_on_path()
    import dataset_worker

    return dataset_worker


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenFE vs baseline benchmark (AnalyzePklAuc-style)."
    )
    parser.add_argument(
        "--kfold-dir",
        default="scripts/kfolds/82_datasets",
        help="Directory relative to RL/ containing fold_1_train.txt and fold_1_test.txt",
    )
    parser.add_argument(
        "--output",
        default="RL/other_work/openfe/openfe_benchmark_results.csv",
        help="Output CSV path (relative to cwd or absolute)",
    )
    parser.add_argument(
        "--max-datasets",
        type=int,
        default=None,
        help="Process at most N datasets (omit for all)",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="If set, only these dataset names (must appear in the fold lists after loading)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--openfe-n-jobs",
        type=int,
        default=4,
        help="OpenFE fit/transform worker processes (default 1 for stable logs; use -1 with care)",
    )
    parser.add_argument(
        "--openfe-n-data-blocks",
        type=int,
        default=4,
        help="OpenFE successive halving blocks (must be 2^k per OpenFE docs)",
    )
    parser.add_argument(
        "--openfe-verbose",
        action="store_true",
        help="Print OpenFE progress",
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=1,
        help="ProcessPoolExecutor workers over datasets (default 1 = sequential). "
        "Each worker loads OpenFE/LightGBM; keep --openfe-n-jobs small (e.g. 1) to avoid CPU oversubscription.",
    )
    args = parser.parse_args()

    rl = _rl_root()
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    _ensure_openfe_dir_on_path()

    Logger.Log(f"Loading datasets from RL={rl}, kfold subdir={args.kfold_dir!r}")
    try:
        original_datasets = load_original_datasets_from_kfold(rl, args.kfold_dir)
    except FileNotFoundError as e:
        Logger.Error(str(e))
        sys.exit(1)

    names = sorted(original_datasets.keys())
    if args.datasets:
        want = {n.casefold(): n for n in args.datasets}
        names = [n for n in names if n.casefold() in want]
        missing = set(want.keys()) - {n.casefold() for n in names}
        if missing:
            Logger.Warn(
                f"Requested dataset names not found in fold lists: {sorted(missing)}"
            )
    if args.max_datasets is not None:
        names = names[: args.max_datasets]

    tasks: List[tuple] = []
    for name in names:
        ds = original_datasets[name]
        target = ds.targetClass
        features = ds.getAllColumnsName(False)
        discrete = ds.getAllDiscreteColumnsName(False)

        n_classes = ds.getNumOfClasses()
        if n_classes != 2:
            Logger.Warn(
                f"Skipping {name}: need binary classification for ROC-AUC parity "
                f"(got {n_classes} classes)"
            )
            continue

        df = ds.df.copy()
        try:
            assert_no_nulls(
                df[features + [target]],
                f"dataset {name}: loaded features and target",
            )
        except AssertionError as e:
            Logger.Warn(str(e))
            continue

        tasks.append(
            (
                str(repo),
                name,
                df,
                features,
                discrete,
                target,
                args.random_state,
                args.openfe_n_jobs,
                args.openfe_n_data_blocks,
                args.openfe_verbose,
            )
        )

    if args.dataset_workers > 1 and args.openfe_n_jobs != 1:
        Logger.Warn(
            "With --dataset-workers > 1, prefer --openfe-n-jobs 1 per process to avoid "
            "oversubscribing CPU/RAM (OpenFE/LightGBM also spawn workers)."
        )

    rows: List[dict]
    if not tasks:
        rows = []
    elif args.dataset_workers <= 1:
        rows = [
            run_single_dataset(
                name,
                df,
                features,
                discrete,
                target,
                rs,
                oj,
                odb,
                ov,
            )
            for (
                _repo,
                name,
                df,
                features,
                discrete,
                target,
                rs,
                oj,
                odb,
                ov,
            ) in tasks
        ]
    else:
        dw = _load_dataset_worker_module()
        ctx = mp.get_context()
        n_workers = max(1, min(args.dataset_workers, len(tasks)))
        Logger.Log(
            f"Running {len(tasks)} datasets with ProcessPoolExecutor "
            f"(max_workers={n_workers}, mp start method={ctx.get_start_method()!r})"
        )
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            rows = list(ex.map(dw.pool_entry, tasks))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(out, index=False)
    Logger.Log(f"Wrote {len(result_df)} rows to {out.resolve()}")


if __name__ == "__main__":
    import time
    start_time = time.time()
    main()
    end_time = time.time()
    print(f"Elapsed time: {end_time - start_time:.2f} seconds")