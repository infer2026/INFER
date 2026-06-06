"""
Autofeat benchmark aligned with RL/scripts/AnalyzePklAuc.py dataset loading and metrics.

Loads the same Dataset objects as AnalyzePklAuc (fold list files under RL/scripts/kfolds/...,
paths relative to the RL/ directory). For each dataset: 5-fold stratified CV (random_state=42),
mean AUC / accuracy / weighted F1 via EvaluationInfo (binary classification only).

Baseline: original feature columns with RandomForest and XGBoost (ClassifierFactory).
Autofeat: per fold, impute NaNs, fit AutoFeatClassifier on train only, transform train/test,
then same classifiers on augmented features.

Run from repository root (EKpy) with PYTHONPATH set so package imports resolve::

    cd /path/to/EKpy
    PYTHONPATH=. RL/other_work/autofeat/.venv312/bin/python RL/other_work/autofeat/benchmark_autofeat.py \\
        --output RL/other_work/autofeat/autofeat_benchmark_results.csv

Prerequisites:
  - Text files ``fold_1_train.txt`` and ``fold_1_test.txt`` inside the kfold directory
    (default ``scripts/kfolds/82_datasets/`` relative to RL/). Each line is a path to a dataset
    file, relative to RL/, as produced by your kfold generation pipeline.
  - Python env: use ``RL/other_work/autofeat/.venv312`` (Python 3.12) after::

        cd RL/other_work/autofeat
        uv venv --python 3.12 .venv312
        uv pip install autofeat xgboost liac-arff "scikit-learn>=1.3,<1.6"

    Pin ``scikit-learn<1.6`` because ``autofeat`` calls ``check_array(..., force_all_finite=...)``,
    which newer sklearn removed. The older ``.venv`` may be Python 3.14 free-threaded where
    numba/llvmlite does not build; use ``.venv312`` if ``rm -rf .venv && uv venv --clear`` fails on NFS.

Non-binary datasets are skipped (same ROC-AUC assumption as EvaluationInfo.get_roc_auc_score).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from autofeat import AutoFeatClassifier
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


def align_augmented_feature_frames(
    X_train_aug: pd.DataFrame, X_test_aug: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    AutoFeat can produce different one-hot columns on train vs test (e.g. rare categories only in train).
    Union columns and fill missing with 0 so downstream RF/XGB see identical schemas.
    """
    X_tr = X_train_aug.copy()
    X_te = X_test_aug.copy()
    all_cols = sorted(set(X_tr.columns) | set(X_te.columns))
    for c in all_cols:
        if c not in X_tr.columns:
            X_tr[c] = 0.0
        if c not in X_te.columns:
            X_te[c] = 0.0
    X_tr = X_tr[all_cols]
    X_te = X_te[all_cols]
    return X_tr, X_te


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


def autofeat_stratified_cv_both_classifiers(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    discrete_feature_names: List[str],
    random_state: int,
    feateng_steps: int,
    classifier_n_jobs: Optional[int] = None,
) -> Tuple[MetricsTriple, MetricsTriple, float, str]:
    """
    Fit AutoFeat once per CV fold, then evaluate RandomForest and XGBoost on the same augmented
    matrices. Returns (metrics_rf, metrics_xgb, mean_n_features_after_autofeat, error_or_empty).
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_rf: List[float] = []
    acc_rf: List[float] = []
    f1_rf: List[float] = []
    auc_xgb: List[float] = []
    acc_xgb: List[float] = []
    f1_xgb: List[float] = []
    n_feat_counts: List[int] = []
    last_err = ""

    selected = feature_columns + [target_column]
    subset = df[selected].copy()
    cat_cols = [c for c in discrete_feature_names if c in feature_columns]

    for fold_idx, (train_idx, test_idx) in enumerate(
        skf.split(subset, subset[target_column])
    ):
        X_train = subset.iloc[train_idx][feature_columns].copy()
        y_train = subset.iloc[train_idx][target_column]
        X_test = subset.iloc[test_idx][feature_columns].copy()
        y_test = subset.iloc[test_idx][target_column]
        # TODO remove null
        X_train_i, X_test_i = impute_train_test(X_train, X_test)

        try:
            afc = AutoFeatClassifier(
                categorical_cols=cat_cols if cat_cols else None,
                feateng_steps=feateng_steps,
                n_jobs=-1,
                verbose=0,
            )
            X_train_aug = afc.fit_transform(X_train_i, y_train)
            X_test_aug = afc.transform(X_test_i)
        except Exception as e:
            last_err = f"fold {fold_idx}: {e!r}"
            Logger.Warn(f"AutoFeat fold {fold_idx} failed for {target_column}: {e}")
            continue

        if isinstance(X_train_aug, np.ndarray):
            X_train_aug = pd.DataFrame(X_train_aug)
        if isinstance(X_test_aug, np.ndarray):
            X_test_aug = pd.DataFrame(X_test_aug)

        X_train_aug = X_train_aug.reset_index(drop=True)
        X_test_aug = X_test_aug.reset_index(drop=True)

        X_train_aug, X_test_aug = align_augmented_feature_frames(
            X_train_aug, X_test_aug
        )

        train_df = X_train_aug.copy()
        train_df[target_column] = y_train.reset_index(drop=True).values
        test_df = X_test_aug.copy()
        test_df[target_column] = y_test.reset_index(drop=True).values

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
                Logger.Warn(f"{clf_name} after AutoFeat fold {fold_idx}: {e}")
                auc_l.append(float("nan"))
                acc_l.append(float("nan"))
                f1_l.append(float("nan"))

    def _mean_triple(a: List[float], b: List[float], c: List[float]) -> MetricsTriple:
        if not a or all(np.isnan(x) for x in a):
            return (float("nan"), float("nan"), float("nan"))
        return (float(np.nanmean(a)), float(np.nanmean(b)), float(np.nanmean(c)))

    if not n_feat_counts:
        nan = (float("nan"), float("nan"), float("nan"))
        return nan, nan, float("nan"), last_err or "all folds failed"

    return (
        _mean_triple(auc_rf, acc_rf, f1_rf),
        _mean_triple(auc_xgb, acc_xgb, f1_xgb),
        float(np.mean(n_feat_counts)),
        "",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autofeat vs baseline benchmark (AnalyzePklAuc-style)."
    )
    parser.add_argument(
        "--kfold-dir",
        default="scripts/kfolds/82_datasets",
        help="Directory relative to RL/ containing fold_1_train.txt and fold_1_test.txt",
    )
    parser.add_argument(
        "--output",
        default="RL/other_work/autofeat/autofeat_benchmark_results.csv",
        help="Output CSV path (relative to cwd or absolute)",
    )
    parser.add_argument(
        "--max-datasets", type=int, default=None, help="Process at most N datasets"
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="If set, only these dataset names (must appear in the fold lists after loading)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--feateng-steps", type=int, default=2, dest="feateng_steps")
    args = parser.parse_args()

    rl = _rl_root()
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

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
        discrete = ds.getAllDiscreteColumnsName(False)

        n_classes = ds.getNumOfClasses()
        if n_classes != 2:
            Logger.Warn(
                f"Skipping {name}: need binary classification for ROC-AUC parity "
                f"(got {n_classes} classes)"
            )
            continue

        df = ds.df.copy()
        Logger.Log(
            f"Dataset {name}: rows={len(df)} features={len(features)} target={target!r}"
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

        arf, axgb, nfeat_auto, err_auto = autofeat_stratified_cv_both_classifiers(
            df,
            features,
            target,
            discrete,
            args.random_state,
            args.feateng_steps,
            classifier_n_jobs=None,
        )

        rows.append(
            {
                "dataset_name": name,
                "n_rows": len(df),
                "n_original_features": len(features),
                "baseline_rf_auc": brf[0],
                "baseline_rf_accuracy": brf[1],
                "baseline_rf_f1": brf[2],
                "baseline_xgb_auc": bxgb[0],
                "baseline_xgb_accuracy": bxgb[1],
                "baseline_xgb_f1": bxgb[2],
                "autofeat_rf_auc": arf[0],
                "autofeat_rf_accuracy": arf[1],
                "autofeat_rf_f1": arf[2],
                "autofeat_xgb_auc": axgb[0],
                "autofeat_xgb_accuracy": axgb[1],
                "autofeat_xgb_f1": axgb[2],
                "autofeat_mean_n_features": nfeat_auto,
                "autofeat_error": err_auto,
            }
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(out, index=False)
    Logger.Log(f"Wrote {len(result_df)} rows to {out.resolve()}")


if __name__ == "__main__":
    main()
