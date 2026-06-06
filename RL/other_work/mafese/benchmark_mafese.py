"""
MAFESE benchmark aligned with RL/scripts/AnalyzePklAuc.py dataset loading and metrics.

Loads the same Dataset objects as AnalyzePklAuc (fold list files under RL/scripts/kfolds/...,
paths relative to the RL/ directory). For each dataset: 5-fold stratified CV (random_state=42),
mean AUC / accuracy / weighted F1 via EvaluationInfo (binary classification only).

Baseline: original feature columns with RandomForest and XGBoost (ClassifierFactory).

MAFESE (per CV fold, no leakage):
  - Impute missing values using train statistics only (same helper as autofeat benchmark).
  - Convert features to float64 ndarray (integer discrete columns preserved as in Dataset).
  - Fit the chosen MAFESE selector on train only (``MhaSelector`` or ``FilterSelector``), then
    ``transform`` train and test to the selected feature subset.
  - Build DataFrames with original column names for selected indices; evaluate with the same
    classifiers as the baseline.

Official library: https://github.com/thieu1995/mafese — docs: https://mafese.readthedocs.io/en/latest/

Run from repository root (EKpy) with PYTHONPATH set so package imports resolve::

    cd /path/to/EKpy
    PYTHONPATH=. RL/other_work/mafese/.venv/bin/python RL/other_work/mafese/benchmark_mafese.py \\
        --output RL/other_work/mafese/mafese_benchmark_results.csv

Python 3.14 (recommended): use **standard** CPython 3.14, not the free-threaded (``3.14t``) build.
``uv venv --python 3.14`` may select ``cpython-3.14.x+freethreaded``, which fails to install
``mafese`` because ``kaleido`` pulls ``orjson``, which does not support free-threaded Python.
Install the regular 3.14 managed by uv and point ``uv venv`` at that executable (see
``requirements-benchmark.txt``). Fallback: ``uv venv --python 3.12 .venv312``.

Prerequisites:
  - ``fold_1_train.txt`` and ``fold_1_test.txt`` under the kfold directory (default
    ``scripts/kfolds/82_datasets/`` relative to RL/), same as ``benchmark_autofeat.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from mafese.filter import FilterSelector
from mafese.wrapper.mha import MhaSelector
from sklearn.model_selection import StratifiedKFold

from Data.Dataset import Dataset
from Evaluation.Classifiers.Classifier import ClassifierFactory
from RL.DatasetUtils import get_datasets_from_file
from Utils.Logger import Logger

MetricsTriple = Tuple[float, float, float]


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


def impute_train_test(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_tr = X_train.copy()
    X_te = X_test.copy()
    for col in X_tr.columns:
        if X_tr[col].isna().all():
            X_tr[col] = 0
            X_te[col] = X_te[col].fillna(0)
            continue
        if pd.api.types.is_numeric_dtype(X_tr[col]):
            med = X_tr[col].median()
            if pd.isna(med):
                med = 0.0
            X_tr[col] = X_tr[col].fillna(med)
            X_te[col] = X_te[col].fillna(med)
        else:
            mode = X_tr[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else ""
            X_tr[col] = X_tr[col].fillna(fill)
            X_te[col] = X_te[col].fillna(fill)
    return X_tr, X_te


def ensure_target_last(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c != target_column]
    cols.append(target_column)
    return df[cols].reset_index(drop=True)


def features_to_float_numpy(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    """MAFESE expects numeric ndarray; cast after imputation (ints/floats from Loader)."""
    X_tr = X_train.to_numpy(dtype=np.float64, copy=True)
    X_te = X_test.to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(X_tr).all() or not np.isfinite(X_te).all():
        raise ValueError("Non-finite values remain after imputation")
    return X_tr, X_te


def build_mafese_selector(
    mode: str,
    mha_optimizer: str,
    mha_estimator: str,
    mha_optimizer_paras: Optional[dict],
    mha_test_size: float,
    filter_method: str,
    filter_n_features: Union[int, float],
    seed: int,
) -> Union[MhaSelector, FilterSelector]:
    if mode == "mha":
        paras = mha_optimizer_paras if mha_optimizer_paras is not None else {"epoch": 30, "pop_size": 20}
        return MhaSelector(
            problem="classification",
            obj_name="AS",
            estimator=mha_estimator,
            optimizer=mha_optimizer,
            optimizer_paras=paras,
            mode="single",
            seed=seed,
            verbose=False,
        )
    if mode == "filter":
        return FilterSelector(
            problem="classification",
            method=filter_method,
            n_features=filter_n_features,
        )
    raise ValueError(f"Unknown --mafese-mode: {mode}")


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


def mafese_stratified_cv_both_classifiers(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    random_state: int,
    mafese_mode: str,
    mha_optimizer: str,
    mha_estimator: str,
    mha_optimizer_paras: Optional[dict],
    mha_test_size: float,
    filter_method: str,
    filter_n_features: Union[int, float],
    classifier_n_jobs: Optional[int] = None,
) -> Tuple[MetricsTriple, MetricsTriple, float, str, str]:
    """
    Fit MAFESE per CV fold; evaluate RF and XGBoost on selected features.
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

    for fold_idx, (train_idx, test_idx) in enumerate(
        skf.split(subset, subset[target_column])
    ):
        X_train = subset.iloc[train_idx][feature_columns].copy()
        y_train = subset.iloc[train_idx][target_column]
        X_test = subset.iloc[test_idx][feature_columns].copy()
        y_test = subset.iloc[test_idx][target_column]

        X_train_i, X_test_i = impute_train_test(X_train, X_test)

        try:
            X_tr_np, X_te_np = features_to_float_numpy(X_train_i, X_test_i)
            y_tr = np.asarray(y_train)
            y_te = np.asarray(y_test)
        except Exception as e:
            last_err = f"fold {fold_idx} prep: {e!r}"
            fold_errs.append(last_err)
            Logger.Warn(f"MAFESE fold {fold_idx} prep failed: {e}")
            continue

        try:
            selector = build_mafese_selector(
                mafese_mode,
                mha_optimizer,
                mha_estimator,
                mha_optimizer_paras,
                mha_test_size,
                filter_method,
                filter_n_features,
                random_state + fold_idx,
            )
            if isinstance(selector, MhaSelector):
                selector.fit(X_tr_np, y_tr, test_size=mha_test_size)
            else:
                selector.fit(X_tr_np, y_tr)
            X_train_sel = selector.transform(X_tr_np)
            X_test_sel = selector.transform(X_te_np)
        except Exception as e:
            last_err = f"fold {fold_idx} mafese: {e!r}"
            fold_errs.append(last_err)
            Logger.Warn(f"MAFESE fold {fold_idx} failed: {e}")
            continue

        idx = np.asarray(selector.selected_feature_indexes, dtype=int)
        if idx.size == 0:
            last_err = f"fold {fold_idx}: no features selected"
            fold_errs.append(last_err)
            Logger.Warn(f"MAFESE fold {fold_idx}: empty selection")
            continue

        names = [feature_columns[i] for i in idx]
        train_df = pd.DataFrame(X_train_sel, columns=names)
        train_df[target_column] = y_train.reset_index(drop=True).values
        test_df = pd.DataFrame(X_test_sel, columns=names)
        test_df[target_column] = y_test.reset_index(drop=True).values

        train_df = ensure_target_last(train_df, target_column)
        test_df = ensure_target_last(test_df, target_column)
        n_feat_counts.append(len(names))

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
                Logger.Warn(f"{clf_name} after MAFESE fold {fold_idx}: {e}")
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MAFESE vs baseline benchmark (AnalyzePklAuc-style)."
    )
    parser.add_argument(
        "--kfold-dir",
        default="scripts/kfolds/82_datasets",
        help="Directory relative to RL/ containing fold_1_train.txt and fold_1_test.txt",
    )
    parser.add_argument(
        "--output",
        default="RL/other_work/mafese/mafese_benchmark_results.csv",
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
        "--mafese-mode",
        choices=("mha", "filter"),
        default="mha",
        help="MAFESE selector: metaheuristic wrapper (mha) or filter (faster)",
    )
    parser.add_argument(
        "--mha-optimizer",
        default="BaseGA",
        help="Mealpy optimizer class name for MhaSelector (see mealpy docs)",
    )
    parser.add_argument(
        "--mha-estimator",
        default="rf",
        help="Internal estimator for MhaSelector: knn,svm,rf,adaboost,xgb,tree,ann",
    )
    parser.add_argument(
        "--mha-epoch",
        type=int,
        default=30,
        help="Optimizer epochs (MhaSelector); lower for quick runs",
    )
    parser.add_argument(
        "--mha-pop-size",
        type=int,
        default=20,
        help="Population size (MhaSelector)",
    )
    parser.add_argument(
        "--mha-test-size",
        type=float,
        default=0.2,
        help="Internal train/val split inside each CV train fold (MhaSelector only)",
    )
    parser.add_argument(
        "--filter-method",
        default="ANOVA",
        help="FilterSelector method (e.g. ANOVA, MI, CHI)",
    )
    parser.add_argument(
        "--filter-n-features",
        type=float,
        default=0.8,
        help="FilterSelector n_features: int count or fraction in (0,1]",
    )
    args = parser.parse_args()

    rl = _rl_root()
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    mha_paras = {"epoch": args.mha_epoch, "pop_size": args.mha_pop_size}
    n_feat_arg: Union[int, float] = args.filter_n_features
    if args.mafese_mode == "filter":
        if n_feat_arg <= 0:
            parser.error("--filter-n-features must be positive")
        if n_feat_arg < 1 and n_feat_arg > 0:
            pass
        elif n_feat_arg >= 1:
            n_feat_arg = int(n_feat_arg)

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

    rows: List[dict] = []

    for name in names:
        ds = original_datasets[name]
        target = ds.targetClass
        features = ds.getAllColumnsName(False)

        n_classes = ds.getNumOfClasses()
        if n_classes != 2:
            Logger.Warn(
                f"Skipping {name}: need binary classification for ROC-AUC parity "
                f"(got {n_classes} classes)"
            )
            continue

        df = ds.df.copy()
        Logger.Log(
            f"Dataset {name}: rows={len(df)} features={len(features)} target={target!r} "
            f"mafese_mode={args.mafese_mode!r}"
        )

        brf = stratified_cv_metrics(
            df,
            features,
            target,
            "RandomForest",
            args.random_state,
            classifier_n_jobs=None,
        )
        bxgb = stratified_cv_metrics(
            df, features, target, "XGBoost", args.random_state, classifier_n_jobs=None
        )

        mrf, mxgb, nfeat_m, fold_errs, err_m = mafese_stratified_cv_both_classifiers(
            df,
            features,
            target,
            args.random_state,
            args.mafese_mode,
            args.mha_optimizer,
            args.mha_estimator,
            mha_paras,
            args.mha_test_size,
            args.filter_method,
            n_feat_arg,
            classifier_n_jobs=None,
        )

        rows.append(
            {
                "dataset_name": name,
                "mafese_mode": args.mafese_mode,
                "n_rows": len(df),
                "n_original_features": len(features),
                "baseline_rf_auc": brf[0],
                "baseline_rf_accuracy": brf[1],
                "baseline_rf_f1": brf[2],
                "baseline_xgb_auc": bxgb[0],
                "baseline_xgb_accuracy": bxgb[1],
                "baseline_xgb_f1": bxgb[2],
                "mafese_rf_auc": mrf[0],
                "mafese_rf_accuracy": mrf[1],
                "mafese_rf_f1": mrf[2],
                "mafese_xgb_auc": mxgb[0],
                "mafese_xgb_accuracy": mxgb[1],
                "mafese_xgb_f1": mxgb[2],
                "mafese_mean_n_features": nfeat_m,
                "mafese_fold_errors": fold_errs,
                "mafese_error": err_m,
            }
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(out, index=False)
    Logger.Log(f"Wrote {len(result_df)} rows to {out.resolve()}")


if __name__ == "__main__":
    main()
