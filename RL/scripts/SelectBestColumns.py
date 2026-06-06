"""
Train/test-aware column selection over generated features.

For each dataset, gather the generated columns from all PKL files produced by
EvaluateModel.py, then perform an OUTER stratified 5-fold split on the rows of
that dataset. Inside each outer fold the train rows are used (with the inner
5-fold CV from ``_calculate_metrics_for_columns``) to choose columns, and the
held-out outer test rows are only touched once at the very end to report the
final score.

Strategies implemented (all reuse a shared per-file inner-CV OOF cache):

1. ``Strategy1_BestFile`` -- pick the single PKL file (5 generated columns)
   with the highest inner-CV AUC. Refit on full outer-train, evaluate on
   outer-test.
2. ``Strategy2_FeatureSelection`` -- importance-ranked K-grid feature
   selection over the union of all 5*N generated columns (plus originals).
3. ``Strategy3_TopKEnsemble`` -- unweighted probability mean across the
   top-K files (K picked by inner-CV ensemble AUC).
3.5. ``Strategy3_5_CaruanaEnsemble`` -- Caruana-style greedy ensemble
   selection *with replacement* over rank-averaged OOF probabilities. Files
   below the originals-only baseline are filtered out. The implicit per-file
   weight is (pick_count / total_picks); each picked file is refit once on
   the full outer-train and its rank-normalised outer-test probas are
   weighted-averaged for the final score.
4. ``Strategy4_LRStacking`` -- second-level Logistic Regression trained on
   the per-file OOF probabilities (eligible files only); applied to the
   per-file outer-test predictions. Learns real-valued (possibly negative)
   weights with L2 regularisation.
5. ``Strategy5_NNLSWeightedEnsemble`` -- non-negative least squares solves
   ``min_w || M_oof @ w - y ||`` then normalises ``w`` to sum to 1.
   Equivalent to picking the best convex combination of base files.

Concurrency: every ``(dataset, outer-fold)`` pair is an independent task run
on a shared ``ThreadPoolExecutor`` (free-threaded CPython 3.14). The worker
budget is split between the fold-level pool and each fold's inner per-file
pool so their product stays ~= ``n_workers``. Concurrent folds are *capped*
so ``inner_workers`` does not collapse to 1 when there are many fold tasks
(most wall time is per-file OOF inside a fold, not across folds). Whenever any
pool is active all classifier fits are pinned to a single thread to avoid CPU
oversubscription. Datasets are prepared (PKL load + master-frame build) in a
parallel first phase before the fold tasks are scheduled.
"""

import glob
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

# Previously used for SFS-based selection (removed: O(F^2) cost did not
# finish in 24h on a 50-PKL dataset). Kept here as reference.
# from sklearn.feature_selection import SelectFromModel, SequentialFeatureSelector
# from sklearn.feature_selection import RFE, RFECV
# from mlxtend.feature_selection import SequentialFeatureSelector as MlxtendSFS
# from boruta import BorutaPy
# import joblib
from sklearn.model_selection import StratifiedKFold

from Evaluation.Classifiers.Classifier import ClassifierFactory
from Properties import Properties
from RL.DatasetUtils import get_value_from_argument
from RL.scripts.AnalyzePklAuc import (
    MetricsResult,
    _calculate_metrics_for_columns,
    _group_file_paths_by_dataset_and_type,
    dataset_name_matches_allowed_stem,
    get_real_cpu_count,
    load_dataset_stems_from_file,
)
from RL.scripts.CompareEvaluation import (
    _get_outer_agent_from_note,
    _set_classifier_from_note,
    assert_gil_disabled,
)
from Utils.Logger import Logger

OUTER_N_SPLITS = 5
INNER_N_SPLITS = 5
RANDOM_STATE = 42
NUM_GENERATED_COLS = 5
# Strategy 2: we previously used SequentialFeatureSelector which costs
# O(F^2 * cv) XGBoost fits per outer fold (~3,800 fits on a 40-feature pool,
# ~25k+ on the unpruned pool) and was the reason a single dataset did not
# finish in 24h. We replace it with importance-ranked K-grid CV:
#   1) one XGBoost fit on the full pool to rank features by gain,
#   2) for each K in S2_K_CANDIDATES, take the top-K (plus original_cols)
#      and score with INNER_N_SPLITS-fold CV,
#   3) pick the K with the best mean inner-CV AUC.
# Total cost: 1 + len(S2_K_CANDIDATES) * INNER_N_SPLITS XGBoost fits per
# outer fold (~36 fits), >100x cheaper than SFS while keeping cross-validated
# model selection over feature-set size.
S2_K_CANDIDATES: Tuple[int, ...] = (5, 10, 15, 20, 30, 40, 60)

# Strategy 3: candidate K values for the top-K file ensemble. Picked via
# inner-CV ensemble AUC on outer-train; only the OOF probas are averaged,
# so the K-grid scan itself is essentially free once OOF is computed.
S3_K_CANDIDATES: Tuple[int, ...] = (1, 2, 3, 5, 10)

# Strategy 3.5: Caruana ensemble selection (with replacement). Picks are
# integer "votes" for a file; final weights are vote_count / total_votes.
S3_5_CARUANA_MAX_ITERS = 50
S3_5_CARUANA_TOL = 1e-5

# Strategies 3.5 / 4 / 5 all gain from dropping files whose inner-CV AUC is
# below the originals-only baseline. The slack lets a file in if it is only
# marginally below baseline (random noise on a small inner CV).
ENSEMBLE_BASELINE_SLACK = 1e-6

# Strategy 4: Logistic Regression stacking on OOF probas.
S4_LR_C = 1.0
S4_LR_MAX_ITER = 1000

# Strategy 5: NNLS-weighted ensemble. NNLS is closed-form on top of the OOF
# matrix; no extra knobs are needed beyond the eligible-file filter.

# ---------------------------------------------------------------------------
# Honest meta-selection / combining configuration.
#
# The per-strategy ``best_inner_cv_auc`` each strategy reports is OPTIMISTIC:
# every strategy tuned its combiner ON those very rows (S4 resubstitutes the
# LR, S5 resubstitutes the NNLS solution, S3 reports the max over its K-grid).
# Comparing those numbers across strategies is therefore unfair. We instead
# cross-fit each strategy's combiner with a second-level ("meta") StratifiedKFold
# over the outer-train rows, evaluating the combiner only on held-out meta rows.
# Because the combiners act purely on the cached per-file OOF matrix this costs
# no extra base-classifier (XGBoost) fits.
# ---------------------------------------------------------------------------

# Second-level CV used to produce the honest per-strategy OOF vector.
META_N_SPLITS = 5
# Master switches. Meta-selection + combining are near-free in base-model terms
# so they default ON; calibration + multi-seed multiply cost and default OFF.
ENABLE_META_SELECTION = True
ENABLE_COMBINING = True

# Selection criteria evaluated by the honest meta-selector. Each maps a
# per-(dataset, fold) strategy to a train-only score; the strategy with the
# best score is "selected" and its untouched test AUC is reported alongside the
# regret versus the oracle (best test AUC over base strategies that fold).
SELECTION_CRITERIA: Tuple[str, ...] = (
    "argmax_inner",      # (a) baseline: argmax legacy (optimistic) inner-CV AUC
    "argmax_honest",     # (b) argmax honest meta-CV OOF AUC
    "multiseed_mean",    # (c) mean honest OOF AUC across INNER_CV_SEEDS
    "mean_minus_std",    # (d) mean(meta-fold AUC) - LAMBDA_STD * std
    "median",            # (d) median meta-fold AUC
    "trimmed_mean",      # (d) trimmed mean of meta-fold AUC
    "bootstrap_lcb",     # (e) lower bootstrap CI bound of OOF AUC (pessimistic)
    "one_se_rule",       # (f) simplest strategy within 1 SE of the best
)
# (d) penalty on the meta-fold AUC standard deviation.
LAMBDA_STD = 1.0
# (f) how many standard errors define the "within 1 SE" band.
ONE_SE_K = 1.0
# (e) bootstrap resamples for the lower-confidence-bound criterion.
BOOTSTRAP_N = 200
BOOTSTRAP_LCB_PCT = 5.0
# (f) simplicity order (lower == simpler); used to break the one-SE tie.
STRATEGY_COMPLEXITY: Dict[str, int] = {
    "Strategy3_TopKEnsemble": 0,
    "Strategy5_NNLSWeightedEnsemble": 1,
    "Strategy4_LRStacking": 2,
}

# Per-file calibration applied to OOF/test probabilities before ensembling.
# Single-model AUC is rank-invariant, so this only moves ENSEMBLE-level AUC.
# Cross-fitted on the inner OOF folds (never fit on the rows it scores).
#   "none"     -- raw probabilities
#   "rank"     -- per-vector rank normalisation (Strategy 3.5 behaviour)
#   "platt"    -- logistic (sigmoid) calibration
#   "isotonic" -- isotonic regression calibration
CALIBRATION_MODE = "none"
CALIBRATION_N_SPLITS = 5

# Multi-seed inner CV for stability. When enabled the per-file OOF + selection
# are repeated for each seed (multiplies base-fit cost), and selection / test
# variance is reported. Kept OFF by default.
ENABLE_MULTISEED = False
INNER_CV_SEEDS: Tuple[int, ...] = (42, 7, 123)

# Names of the new combining strategies (ensembles of strategies).
COMBINING_STRATEGY_NAMES: Tuple[str, ...] = (
    "MeanOfStrategies",
    "SuperLearner_NNLS",
    "SuperLearner_LR",
    "Blend_S4_S5",
)

# When work is run under thread-level concurrency (the dataset/fold-level pool
# and/or an inner file-level pool), every XGBoost fit must stay single-threaded:
# otherwise dozens of concurrently-fitting boosters each grab all cores and the
# machine thrashes. This module-level flag is flipped on once we know the run is
# parallel, and is OR-ed with the local inner-pool width when deciding n_jobs.
_FORCE_CLASSIFIER_SINGLE_THREAD = False


def _classifier_n_jobs(inner_workers: int) -> Optional[int]:
    """Return the ``n_jobs`` to hand to each classifier fit.

    ``None`` lets XGBoost use all cores; ``1`` pins it to a single thread. We
    pin to one thread whenever there is any concurrency -- either the local
    inner pool fans out (``inner_workers > 1``) or a higher-level dataset/fold
    pool is active (``_FORCE_CLASSIFIER_SINGLE_THREAD``).
    """
    if inner_workers > 1 or _FORCE_CLASSIFIER_SINGLE_THREAD:
        return 1
    return None


def _collect_full_weight_pkl_files(log_folder_path: str) -> List[Tuple[str, str]]:
    """Walk ``fold_*_train/full_weight/*.pkl`` like CompareEvaluation does."""
    pkl_files: List[Tuple[str, str]] = []
    fold_dirs = sorted(glob.glob(os.path.join(log_folder_path, "fold_*_train")))
    for fold_dir in fold_dirs:
        fold_name = os.path.basename(fold_dir)
        full_weight_dir = os.path.join(fold_dir, "full_weight")
        if not os.path.isdir(full_weight_dir):
            continue
        for f in sorted(glob.glob(os.path.join(full_weight_dir, "*.pkl"))):
            pkl_files.append((f, fold_name))
    return pkl_files


def _split_pkl_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], str]:
    """Layout: original_cols..., 5 generated cols, target. (See AnalyzePklAuc.)"""
    all_columns = list(df.columns)
    target_column = all_columns[-1]
    generated_columns = all_columns[-(NUM_GENERATED_COLS + 1) : -1]
    original_columns = all_columns[: -(NUM_GENERATED_COLS + 1)]
    return original_columns, generated_columns, target_column


def _build_dataset_master_df(
    file_paths: List[str],
) -> Tuple[pd.DataFrame, List[str], List[List[str]], str]:
    """
    Load every PKL file for one dataset and build a single combined DataFrame
    that contains the original columns + the union of all generated columns +
    target.

    Returns ``(master_df, original_cols, per_file_gen_cols, target_col)``
    where ``per_file_gen_cols[i]`` is the list of 5 generated column names
    contributed by ``file_paths[i]``. All PKL files for one dataset share the
    same rows and original columns; we just merge in the distinct generated
    columns from each file.
    """
    if not file_paths:
        raise ValueError("No PKL files provided")

    first_df = pd.read_pickle(file_paths[0]).reset_index(drop=True)
    original_cols, _, target_col = _split_pkl_columns(first_df)
    master_df = first_df[original_cols + [target_col]].copy()

    per_file_gen_cols: List[List[str]] = []
    seen_gen_cols: set = set()
    extra_cols: List[pd.Series] = []
    for fp in file_paths:
        df = pd.read_pickle(fp).reset_index(drop=True)
        _, gen_cols, _ = _split_pkl_columns(df)
        per_file_gen_cols.append(list(gen_cols))
        for col_name in gen_cols:
            if col_name in seen_gen_cols:
                continue
            seen_gen_cols.add(col_name)
            extra_cols.append(df[col_name].rename(col_name))

    if extra_cols:
        gen_df = pd.concat(extra_cols, axis=1)
        master_df = pd.concat(
            [master_df.drop(columns=[target_col]), gen_df, master_df[[target_col]]],
            axis=1,
        )
    return master_df, original_cols, per_file_gen_cols, target_col


def _evaluate_on_holdout(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    classifier_n_jobs: Optional[int] = None,
) -> MetricsResult:
    """Fit on ``train_df`` and evaluate on ``test_df``. No internal CV here."""
    selected = feature_columns + [target_column]
    classifier = ClassifierFactory.create(n_jobs=classifier_n_jobs)
    try:
        classifier.buildClassifier(train_df[selected].copy())
        eval_info = classifier.evaluateClassifier(test_df[selected].copy())
        return MetricsResult(
            auc=eval_info.get_roc_auc_score(),
            accuracy=eval_info.get_accuracy_score(),
            f1=eval_info.get_f1_score(),
        )
    except Exception as ex:
        Logger.Error("Holdout evaluation failed", ex=ex)
        return MetricsResult(
            auc=float("nan"), accuracy=float("nan"), f1=float("nan")
        )


class _SklearnClassifierAdapter(ClassifierMixin, BaseEstimator):
    """
    Adapt the project's ``IClassifier`` to the sklearn estimator interface so
    that ``SequentialFeatureSelector`` (and friends) can drive it. We accept
    both DataFrames and numpy arrays; when sklearn passes a numpy array we
    reconstruct a DataFrame with stable column names so the inner
    ``ClassifierWrapper`` can still detect categorical columns.
    """

    # sklearn >= 1.6 relies on __sklearn_tags__ to know we're a classifier;
    # the legacy attribute keeps older versions happy too.
    _estimator_type = "classifier"

    def __init__(self, n_jobs: Optional[int] = 1, feature_names: Optional[List[str]] = None):
        self.n_jobs = n_jobs
        self.feature_names = feature_names

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags.poor_score = True
        return tags

    def _as_dataframe(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        names = self.feature_names
        if names is None or len(names) != X.shape[1]:
            names = [f"col_{i}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=names)

    def fit(self, X, y):
        df = self._as_dataframe(X).copy()
        target_name = "__target__"
        df[target_name] = np.asarray(y)
        self._target_name = target_name
        self.classes_ = np.unique(np.asarray(y))
        self._classifier = ClassifierFactory.create(n_jobs=self.n_jobs)
        self._classifier.buildClassifier(df)
        return self

    def predict_proba(self, X):
        df = self._as_dataframe(X).copy()
        df[self._target_name] = self.classes_[0]
        eval_info = self._classifier.evaluateClassifier(df)
        return eval_info.scoreDistPerInstance

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_.take(np.argmax(proba, axis=1), axis=0)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Expose the underlying booster's importances so ``SelectFromModel``
        can use this adapter as a prefit feature ranker.

        The importances are aggregated back to the *input* feature space:
        ``ClassifierWrapper`` runs a ``OneHotEncoder`` on categorical/int
        columns before fitting, so the raw ``feature_importances_`` vector has
        one entry per post-encoding column (e.g. 392 entries for 186 input
        columns). Without aggregation, ``np.argsort`` yields indices that
        overflow the original feature list and break callers that map
        positions back to column names.
        """
        inner = self._classifier
        # XGBoostClassifier / ClassifierWrapper both stash the sklearn-side
        # estimator on ``.cls``.
        underlying = getattr(inner, "cls", inner)
        raw = getattr(underlying, "feature_importances_", None)
        if raw is None:
            raise AttributeError(
                f"Underlying classifier {type(underlying).__name__} has no "
                "feature_importances_; cannot use with SelectFromModel."
            )
        raw = np.asarray(raw, dtype=float)

        ct = getattr(inner, "column_transformer", None)
        input_features = list(self.feature_names) if self.feature_names else None
        if ct is None or input_features is None or len(raw) == len(input_features):
            return raw

        # Build a post-transform-name -> source-input-column map from the
        # ColumnTransformer's fitted transformers, then sum importances per
        # source column in the original input order.
        col_to_src: Dict[str, str] = {}
        for name, trans, cols in ct.transformers_:
            if trans == "drop" or cols is None:
                continue
            if hasattr(trans, "categories_"):
                for src_col, cats in zip(cols, trans.categories_):
                    for cat in cats:
                        col_to_src[f"{name}__{src_col}_{cat}"] = src_col
            else:
                for src_col in cols:
                    col_to_src[f"{name}__{src_col}"] = src_col

        out_names = ct.get_feature_names_out(input_features)
        if len(out_names) != len(raw):
            # Shouldn't happen, but fall back to raw rather than crash silently.
            return raw

        agg: Dict[str, float] = {c: 0.0 for c in input_features}
        for name, val in zip(out_names, raw):
            src = col_to_src.get(name)
            if src is None:
                # Names from passthrough/remainder may be prefixed differently
                # across sklearn versions; try a best-effort suffix match.
                for c in input_features:
                    if name.endswith("__" + c) or name == c:
                        src = c
                        break
            if src is not None:
                agg[src] += float(val)
        return np.array([agg[c] for c in input_features], dtype=float)


def _compute_per_file_oof_proba(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    target_col: str,
    train_idx: np.ndarray,
    n_workers: int,
    seed: int = RANDOM_STATE,
) -> List[Tuple[np.ndarray, float]]:
    """
    For each file, run inner StratifiedKFold on the outer-train rows and
    return ``(oof_positive_proba, inner_cv_auc)``. ``oof_positive_proba`` is a
    1-D float array of length ``len(train_idx)`` (probability of the positive
    class for each train row, predicted out-of-fold).

    Shared by Strategy 1 (pick highest-AUC file) and Strategy 3 (rank files
    by AUC and ensemble probabilities), avoiding a 2x duplicated CV cost.
    ``seed`` controls the inner-fold shuffle (used by multi-seed stability).
    """
    from sklearn.metrics import roc_auc_score

    train_df = master_df.iloc[train_idx].reset_index(drop=True)
    y = train_df[target_col].to_numpy()
    inner_skf = StratifiedKFold(
        n_splits=INNER_N_SPLITS, shuffle=True, random_state=seed
    )
    inner_splits = list(inner_skf.split(np.zeros(len(train_df)), y))
    classifier_n_jobs = _classifier_n_jobs(n_workers)

    def run_file(i: int) -> Tuple[np.ndarray, float]:
        gen_cols = per_file_gen_cols[i]
        feats_with_target = original_cols + gen_cols + [target_col]
        oof = np.full(len(train_df), np.nan)
        for tr_idx, val_idx in inner_splits:
            try:
                cls = ClassifierFactory.create(n_jobs=classifier_n_jobs)
                cls.buildClassifier(
                    train_df.iloc[tr_idx][feats_with_target].copy()
                )
                info = cls.evaluateClassifier(
                    train_df.iloc[val_idx][feats_with_target].copy()
                )
                oof[val_idx] = info.scoreDistPerInstance[:, 1]
            except Exception as ex:
                Logger.Error(f"OOF inner fold failed for file index {i}", ex=ex)
        try:
            mask = ~np.isnan(oof)
            inner_auc = (
                float(roc_auc_score(y[mask], oof[mask]))
                if mask.sum() > 0
                else float("nan")
            )
        except Exception:
            inner_auc = float("nan")
        return oof, inner_auc

    n_files = len(per_file_gen_cols)
    if n_workers > 1 and n_files > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, n_files)) as ex:
            return list(ex.map(run_file, range(n_files)))
    return [run_file(i) for i in range(n_files)]


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """``roc_auc_score`` that returns NaN on any error / all-NaN input."""
    from sklearn.metrics import roc_auc_score
    mask = ~np.isnan(scores)
    if mask.sum() == 0:
        return float("nan")
    try:
        return float(roc_auc_score(y_true[mask], scores[mask]))
    except Exception:
        return float("nan")


def _rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Per-array rank / n in [0, 1]; NaNs stay NaN."""
    from scipy.stats import rankdata
    out = np.full_like(arr, np.nan, dtype=float)
    mask = ~np.isnan(arr)
    if mask.any():
        out[mask] = rankdata(arr[mask], method="average") / mask.sum()
    return out


def _ensemble_metrics(
    test_proba: np.ndarray, y_train: np.ndarray, y_test: np.ndarray,
) -> Tuple[float, float, float]:
    """AUC + 0.5-threshold accuracy/F1 for a 1-D positive-class score array."""
    from sklearn.metrics import accuracy_score, f1_score
    auc = _safe_auc(y_test, test_proba)
    try:
        classes = np.unique(y_train)
        if len(classes) == 2:
            preds = np.where(test_proba >= 0.5, classes[1], classes[0])
        else:
            preds = (test_proba >= 0.5).astype(int)
        acc = float(accuracy_score(y_test, preds))
        f1v = float(f1_score(y_test, preds, average="weighted"))
    except Exception:
        acc, f1v = float("nan"), float("nan")
    return auc, acc, f1v


def _refit_files_on_train_predict_test(
    file_indices: List[int],
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
) -> Dict[int, np.ndarray]:
    """
    For each requested file index, fit the classifier on the full outer-train
    (originals + that file's 5 generated columns) and return its positive-
    class probabilities on outer-test. Failures are silently dropped.
    """
    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]
    classifier_n_jobs = _classifier_n_jobs(n_workers)

    def fit_one(i: int) -> Tuple[int, Optional[np.ndarray]]:
        feats_with_target = original_cols + per_file_gen_cols[i] + [target_col]
        try:
            cls = ClassifierFactory.create(n_jobs=classifier_n_jobs)
            cls.buildClassifier(train_df[feats_with_target].copy())
            info = cls.evaluateClassifier(test_df[feats_with_target].copy())
            return i, info.scoreDistPerInstance[:, 1]
        except Exception as ex:
            Logger.Error(f"Outer-train refit failed for file index {i}", ex=ex)
            return i, None

    if n_workers > 1 and len(file_indices) > 1:
        with ThreadPoolExecutor(
            max_workers=min(n_workers, len(file_indices))
        ) as ex:
            results = list(ex.map(fit_one, file_indices))
    else:
        results = [fit_one(i) for i in file_indices]
    return {i: arr for i, arr in results if arr is not None}


def _eligible_files_mask(
    file_aucs: np.ndarray, baseline_train_auc: float
) -> np.ndarray:
    """File-level filter: keep files whose inner-CV AUC is not below the
    originals-only baseline (with a small slack). Falls back to "all finite"
    if every file is below baseline (avoids producing an empty ensemble)."""
    eligible = np.isfinite(file_aucs)
    if not np.isnan(baseline_train_auc):
        eligible = eligible & (
            file_aucs >= baseline_train_auc - ENSEMBLE_BASELINE_SLACK
        )
    if not eligible.any():
        eligible = np.isfinite(file_aucs)
    return eligible


# ===========================================================================
# Honest meta-selection machinery.
#
# A "combiner" maps a per-file OOF training matrix ``M_tr`` (n_tr, F) and labels
# ``y_tr`` to a callable that scores any apply matrix ``M_ap`` (n_ap, F). All
# combiners operate purely on cached per-file OOF / per-file refit-on-test
# matrices, so cross-fitting them costs no XGBoost fits. Each combiner returns
# ``(proba, params)`` where ``params`` carries strategy-specific reporting info.
# ===========================================================================


def _per_col_auc(M: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ROC-AUC of each column of ``M`` against ``y`` (NaN-safe)."""
    return np.array([_safe_auc(y, M[:, f]) for f in range(M.shape[1])], dtype=float)


def _calibrate_vector(
    scores_fit: np.ndarray,
    y_fit: np.ndarray,
    scores_apply: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Fit a 1-D calibrator on ``(scores_fit, y_fit)`` and transform
    ``scores_apply``. Monotonic, so single-vector AUC is preserved; only the
    cross-file scale changes (which matters once vectors are averaged)."""
    if mode in ("none", None):
        return scores_apply
    if mode == "rank":
        # Rank-normalisation is independent of any fit data.
        return _rank_normalize(scores_apply)
    fit_mask = ~np.isnan(scores_fit)
    if fit_mask.sum() < 3 or len(np.unique(y_fit[fit_mask])) < 2:
        return scores_apply
    try:
        if mode == "platt":
            from sklearn.linear_model import LogisticRegression

            lr = LogisticRegression(solver="lbfgs", max_iter=1000)
            lr.fit(scores_fit[fit_mask].reshape(-1, 1), y_fit[fit_mask])
            out = np.full_like(scores_apply, np.nan, dtype=float)
            ap_mask = ~np.isnan(scores_apply)
            out[ap_mask] = lr.predict_proba(
                scores_apply[ap_mask].reshape(-1, 1)
            )[:, 1]
            return out
        if mode == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(scores_fit[fit_mask], y_fit[fit_mask].astype(float))
            out = np.full_like(scores_apply, np.nan, dtype=float)
            ap_mask = ~np.isnan(scores_apply)
            out[ap_mask] = iso.predict(scores_apply[ap_mask])
            return out
    except Exception as ex:
        Logger.Error(f"Calibration ({mode}) failed; using raw scores", ex=ex)
    return scores_apply


def _calibrate_matrix_crossfit(
    M_oof: np.ndarray, y: np.ndarray, M_test: np.ndarray, mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cross-fitted per-file calibration of an OOF matrix and the matching
    test matrix. For the OOF matrix each row is calibrated by a calibrator fit
    on the OTHER cross-fit folds (never on itself); the test matrix uses a
    calibrator fit on the full OOF column. Returns calibrated ``(M_oof, M_test)``.
    """
    if mode in ("none", None):
        return M_oof, M_test
    if mode == "rank":
        cal_oof = np.vstack([_rank_normalize(M_oof[:, f]) for f in range(M_oof.shape[1])]).T
        cal_test = np.vstack([_rank_normalize(M_test[:, f]) for f in range(M_test.shape[1])]).T
        return cal_oof, cal_test

    n, F = M_oof.shape
    cal_oof = np.full_like(M_oof, np.nan, dtype=float)
    n_splits = _safe_n_splits(y, CALIBRATION_N_SPLITS)
    if n_splits < 2:
        return M_oof, M_test
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(np.zeros(n), y))
    for f in range(F):
        col = M_oof[:, f]
        for tr, val in splits:
            cal_oof[val, f] = _calibrate_vector(col[tr], y[tr], col[val], mode)
        # Test column: calibrator fit on the full OOF column.
        M_test[:, f] = _calibrate_vector(col, y, M_test[:, f], mode)
    return cal_oof, M_test


def _combiner_topk(M_tr, y_tr, M_ap, baseline_auc=None):
    """Top-K file ensemble: rank files by per-column inner AUC on ``M_tr``,
    pick K (over ``S3_K_CANDIDATES``) by the OOF ensemble AUC, average the
    top-K columns of ``M_ap``."""
    F = M_tr.shape[1]
    file_aucs = _per_col_auc(M_tr, y_tr)
    if not np.isfinite(file_aucs).any():
        return np.full(M_ap.shape[0], np.nan), {"best_k": 0, "selected": []}
    order = np.argsort(-np.where(np.isfinite(file_aucs), file_aucs, -np.inf))
    k_grid = sorted({min(k, F) for k in S3_K_CANDIDATES if k > 0})
    best_k, best_auc = k_grid[0], -np.inf
    for k in k_grid:
        top = order[:k]
        ens = np.nanmean(M_tr[:, top], axis=1)
        a = _safe_auc(y_tr, ens)
        if np.isfinite(a) and a > best_auc:
            best_auc, best_k = a, int(k)
    top = [int(i) for i in order[:best_k]]
    pred = np.nanmean(M_ap[:, top], axis=1)
    return pred, {"best_k": int(best_k), "selected": top, "inner_auc": float(best_auc)}


def _combiner_lr(M_tr, y_tr, M_ap, baseline_auc=None):
    """LR stacking over eligible per-file OOF columns."""
    from sklearn.linear_model import LogisticRegression

    file_aucs = _per_col_auc(M_tr, y_tr)
    eligible = _eligible_files_mask(
        file_aucs, baseline_auc if baseline_auc is not None else float("nan")
    )
    idx = [int(i) for i in np.where(eligible)[0]]
    fail = (
        np.full(M_ap.shape[0], np.nan),
        {"eligible": idx, "mean_abs_coef": float("nan"), "intercept": float("nan")},
    )
    if not idx:
        return fail
    Xtr, Xap = M_tr[:, idx], M_ap[:, idx]
    nan_mean = np.nanmean(Xtr) if np.isnan(Xtr).any() else 0.5
    Xtr = np.nan_to_num(Xtr, nan=nan_mean)
    Xap = np.nan_to_num(Xap, nan=nan_mean)
    try:
        lr = LogisticRegression(
            l1_ratio=0, C=S4_LR_C, solver="liblinear", max_iter=S4_LR_MAX_ITER
        )
        lr.fit(Xtr, y_tr)
    except Exception as ex:
        Logger.Error("Strategy 4 LR combiner fit failed", ex=ex)
        return fail
    pred = lr.predict_proba(Xap)[:, 1]
    return pred, {
        "eligible": idx,
        "mean_abs_coef": float(np.mean(np.abs(lr.coef_))),
        "intercept": float(lr.intercept_[0]),
    }


def _combiner_nnls(M_tr, y_tr, M_ap, baseline_auc=None):
    """NNLS-weighted ensemble over eligible per-file OOF columns."""
    from scipy.optimize import nnls

    file_aucs = _per_col_auc(M_tr, y_tr)
    eligible = _eligible_files_mask(
        file_aucs, baseline_auc if baseline_auc is not None else float("nan")
    )
    idx = [int(i) for i in np.where(eligible)[0]]
    fail = (
        np.full(M_ap.shape[0], np.nan),
        {"eligible": idx, "weights": {}, "num_nonzero": 0},
    )
    if not idx:
        return fail
    Xtr, Xap = M_tr[:, idx], M_ap[:, idx]
    nan_mean = np.nanmean(Xtr) if np.isnan(Xtr).any() else 0.5
    Xtr = np.nan_to_num(Xtr, nan=nan_mean)
    Xap = np.nan_to_num(Xap, nan=nan_mean)
    try:
        w, _ = nnls(Xtr, y_tr.astype(float))
    except Exception as ex:
        Logger.Error("Strategy 5 NNLS combiner solve failed", ex=ex)
        return fail
    s = float(w.sum())
    if s <= 0:
        w = np.ones_like(w)
        s = float(w.sum())
    wn = w / s
    pred = Xap @ wn
    weights = {idx[j]: float(wn[j]) for j in range(len(idx)) if wn[j] > 0}
    return pred, {"eligible": idx, "weights": weights, "num_nonzero": len(weights)}


# Map base strategy name -> combiner function.
_BASE_COMBINERS = {
    "Strategy3_TopKEnsemble": _combiner_topk,
    "Strategy4_LRStacking": _combiner_lr,
    "Strategy5_NNLSWeightedEnsemble": _combiner_nnls,
}


def _safe_n_splits(y: np.ndarray, requested: int) -> int:
    """Largest StratifiedKFold split count <= ``requested`` that every class
    can populate (>=2 to be meaningful)."""
    if len(y) == 0:
        return 0
    _, counts = np.unique(y, return_counts=True)
    return int(min(requested, counts.min())) if counts.size else 0


def _honest_oof(
    combiner, M_oof: np.ndarray, y_train: np.ndarray, baseline_auc: float,
    seed: int = RANDOM_STATE,
) -> Tuple[np.ndarray, List[float]]:
    """Combiner-level meta-CV: cross-fit ``combiner`` over the outer-train rows
    so each row is scored by a combiner that never saw it. Returns the honest
    OOF probability vector (len N_train) and the per-meta-fold AUC list."""
    n = len(y_train)
    oof = np.full(n, np.nan)
    fold_aucs: List[float] = []
    n_splits = _safe_n_splits(y_train, META_N_SPLITS)
    if n_splits < 2:
        return oof, fold_aucs
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, val in skf.split(np.zeros(n), y_train):
        try:
            pred, _ = combiner(M_oof[tr], y_train[tr], M_oof[val], baseline_auc)
        except Exception as ex:
            Logger.Error("Honest meta-CV combiner fold failed", ex=ex)
            pred = np.full(len(val), np.nan)
        oof[val] = pred
        fold_aucs.append(_safe_auc(y_train[val], pred))
    return oof, fold_aucs


def _score_strategy(
    combiner, M_oof: np.ndarray, M_test: np.ndarray, y_train: np.ndarray,
    y_test: np.ndarray, baseline_auc: float, seeds: Tuple[int, ...],
) -> Dict:
    """Run one base strategy's combiner and return both the honest meta-CV OOF
    signal and the final outer-test prediction (combiner fit on the full
    outer-train OOF)."""
    test_proba, params = combiner(M_oof, y_train, M_test, baseline_auc)
    # Legacy (optimistic) resubstitution inner-CV AUC: fit on full OOF, score
    # the same rows. Reproduces the number the old strategies reported.
    resub_proba, _ = combiner(M_oof, y_train, M_oof, baseline_auc)
    legacy_inner_auc = _safe_auc(y_train, resub_proba)

    oof_per_seed: List[np.ndarray] = []
    fold_aucs_primary: List[float] = []
    for si, s in enumerate(seeds):
        oof_s, fa = _honest_oof(combiner, M_oof, y_train, baseline_auc, seed=s)
        oof_per_seed.append(oof_s)
        if si == 0:
            fold_aucs_primary = fa
    oof_proba = (
        np.nanmean(np.vstack(oof_per_seed), axis=0)
        if oof_per_seed else np.full(len(y_train), np.nan)
    )
    per_seed_auc = [_safe_auc(y_train, o) for o in oof_per_seed]
    honest_oof_auc = _safe_auc(y_train, oof_proba)

    auc, acc, f1 = _ensemble_metrics(test_proba, y_train, y_test)
    return {
        "test_auc": auc,
        "test_accuracy": acc,
        "test_f1": f1,
        "best_inner_cv_auc": float(legacy_inner_auc),
        "honest_oof_auc": float(honest_oof_auc),
        "oof_fold_aucs": fold_aucs_primary,
        "per_seed_honest_auc": per_seed_auc,
        "oof_proba": oof_proba,
        "test_proba": test_proba,
        "params": params,
    }


def _mean_finite(vals) -> float:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _std_finite(vals) -> float:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.std()) if arr.size else float("nan")


def _trimmed_mean(vals, proportion: float = 0.2) -> float:
    arr = np.asarray([v for v in vals if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    arr = np.sort(arr)
    k = int(np.floor(arr.size * proportion))
    trimmed = arr[k: arr.size - k] if arr.size - 2 * k > 0 else arr
    return float(trimmed.mean())


def _bootstrap_lcb(
    y: np.ndarray, proba: np.ndarray, n: int = BOOTSTRAP_N,
    pct: float = BOOTSTRAP_LCB_PCT, seed: int = RANDOM_STATE,
) -> float:
    """Lower confidence bound of OOF AUC via row bootstrap (pessimistic)."""
    mask = ~np.isnan(proba)
    yy, pp = y[mask], proba[mask]
    if len(yy) < 10 or len(np.unique(yy)) < 2:
        return _safe_auc(y, proba)
    rng = np.random.default_rng(seed)
    aucs: List[float] = []
    N = len(yy)
    for _ in range(n):
        idx = rng.integers(0, N, N)
        a = _safe_auc(yy[idx], pp[idx])
        if np.isfinite(a):
            aucs.append(a)
    if not aucs:
        return float("nan")
    return float(np.percentile(aucs, pct))


def _meta_select_one_fold(
    base_results: Dict[str, Dict], y_train: np.ndarray, oracle_auc: float,
) -> Dict[str, Dict]:
    """Apply each selection criterion to pick a base strategy using TRAIN-only
    signal. Returns ``{criterion: {selected_strategy, test_auc, regret}}``."""
    names = list(base_results.keys())

    def _argmax(score_fn) -> Optional[str]:
        best_n, best_s = None, -np.inf
        for n in names:
            try:
                s = score_fn(base_results[n])
            except Exception:
                s = float("nan")
            if np.isfinite(s) and s > best_s:
                best_s, best_n = s, n
        return best_n

    selectors = {
        "argmax_inner": lambda: _argmax(lambda r: r["best_inner_cv_auc"]),
        "argmax_honest": lambda: _argmax(lambda r: r["honest_oof_auc"]),
        "multiseed_mean": lambda: _argmax(
            lambda r: _mean_finite(r["per_seed_honest_auc"])
        ),
        "mean_minus_std": lambda: _argmax(
            lambda r: _mean_finite(r["oof_fold_aucs"])
            - LAMBDA_STD * _std_finite(r["oof_fold_aucs"])
        ),
        "median": lambda: _argmax(
            lambda r: float(
                np.nanmedian(r["oof_fold_aucs"]) if r["oof_fold_aucs"] else np.nan
            )
        ),
        "trimmed_mean": lambda: _argmax(lambda r: _trimmed_mean(r["oof_fold_aucs"])),
        "bootstrap_lcb": lambda: _argmax(
            lambda r: _bootstrap_lcb(y_train, r["oof_proba"])
        ),
        "one_se_rule": lambda: _one_se_rule(base_results, names),
    }

    out: Dict[str, Dict] = {}
    for crit in SELECTION_CRITERIA:
        sel = selectors.get(crit, lambda: None)()
        ta = base_results[sel]["test_auc"] if sel else float("nan")
        regret = (
            float(oracle_auc - ta)
            if np.isfinite(oracle_auc) and np.isfinite(ta)
            else float("nan")
        )
        out[crit] = {
            "selected_strategy": sel,
            "test_auc": float(ta) if ta is not None else float("nan"),
            "regret": regret,
        }
    return out


def _one_se_rule(base_results: Dict[str, Dict], names: List[str]) -> Optional[str]:
    """One-standard-error rule: among strategies whose mean meta-fold AUC is
    within 1 SE of the best, pick the simplest (by STRATEGY_COMPLEXITY)."""
    means = {n: _mean_finite(base_results[n]["oof_fold_aucs"]) for n in names}
    valid = {n: m for n, m in means.items() if np.isfinite(m)}
    if not valid:
        return None
    best_n = max(valid, key=valid.get)
    folds = base_results[best_n]["oof_fold_aucs"]
    nf = sum(1 for v in folds if v is not None and np.isfinite(v))
    se = _std_finite(folds) / np.sqrt(nf) if nf > 0 else 0.0
    if not np.isfinite(se):
        se = 0.0
    thresh = valid[best_n] - ONE_SE_K * se
    candidates = [n for n, m in valid.items() if m >= thresh]
    return min(candidates, key=lambda n: STRATEGY_COMPLEXITY.get(n, 99))


def _combine_metrics(
    proba: np.ndarray, y_train: np.ndarray, y_test: np.ndarray,
    oof_proba: Optional[np.ndarray] = None,
) -> Dict:
    auc, acc, f1 = _ensemble_metrics(proba, y_train, y_test)
    honest = (
        _safe_auc(y_train, oof_proba) if oof_proba is not None else float("nan")
    )
    return {
        "test_auc": auc, "test_accuracy": acc, "test_f1": f1,
        "best_inner_cv_auc": float(honest),
        "honest_oof_auc": float(honest),
    }


def _combine_strategies(
    base_results: Dict[str, Dict], y_train: np.ndarray, y_test: np.ndarray,
) -> Dict[str, Dict]:
    """Build the ensemble-of-strategies entries from the base strategy OOF and
    test vectors. Meta-weights are learned on the HONEST OOF matrix so they do
    not overfit to whichever base strategy resubstitutes best."""
    from itertools import combinations

    names = list(base_results.keys())
    Z_oof = np.column_stack([base_results[n]["oof_proba"] for n in names])
    Z_test = np.column_stack([base_results[n]["test_proba"] for n in names])

    def _impute(M: np.ndarray) -> np.ndarray:
        out = M.copy()
        for c in range(out.shape[1]):
            col = out[:, c]
            m = np.isnan(col)
            if m.any():
                fill = np.nanmean(col) if (~m).any() else 0.5
                col[m] = fill
        return out

    Z_oof_i = _impute(Z_oof)
    Z_test_i = _impute(Z_test)
    out: Dict[str, Dict] = {}

    # MeanOfStrategies: pick the subset maximising honest-OOF AUC of the mean.
    best_sub, best_auc = None, -np.inf
    for r in range(1, len(names) + 1):
        for sub in combinations(range(len(names)), r):
            ens = np.nanmean(Z_oof[:, sub], axis=1)
            a = _safe_auc(y_train, ens)
            if np.isfinite(a) and a > best_auc:
                best_auc, best_sub = a, sub
    if best_sub is None:
        best_sub = tuple(range(len(names)))
    mean_oof = np.nanmean(Z_oof[:, best_sub], axis=1)
    mean_test = np.nanmean(Z_test[:, best_sub], axis=1)
    out["MeanOfStrategies"] = {
        **_combine_metrics(mean_test, y_train, y_test, mean_oof),
        "selected_subset": "+".join(names[i] for i in best_sub),
    }

    # SuperLearner (NNLS meta-weights on the strategy OOF matrix).
    try:
        from scipy.optimize import nnls

        w, _ = nnls(Z_oof_i, y_train.astype(float))
        s = float(w.sum())
        if s <= 0:
            w = np.ones_like(w)
            s = float(w.sum())
        wn = w / s
        sl_oof = Z_oof_i @ wn
        sl_test = Z_test_i @ wn
        out["SuperLearner_NNLS"] = {
            **_combine_metrics(sl_test, y_train, y_test, sl_oof),
            "weights": ";".join(
                f"{names[i]}:{wn[i]:.3f}" for i in range(len(names))
            ),
        }
    except Exception as ex:
        Logger.Error("SuperLearner NNLS failed", ex=ex)
        out["SuperLearner_NNLS"] = _combine_metrics(
            np.full(len(y_test), np.nan), y_train, y_test
        )

    # SuperLearner (LogisticRegression meta-learner).
    try:
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=S4_LR_C, solver="liblinear", max_iter=S4_LR_MAX_ITER)
        lr.fit(Z_oof_i, y_train)
        sl_oof = lr.predict_proba(Z_oof_i)[:, 1]
        sl_test = lr.predict_proba(Z_test_i)[:, 1]
        # Honest OOF AUC for the LR meta-learner via a light meta-CV.
        honest_oof = np.full(len(y_train), np.nan)
        ns = _safe_n_splits(y_train, META_N_SPLITS)
        if ns >= 2:
            skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=RANDOM_STATE)
            for tr, val in skf.split(np.zeros(len(y_train)), y_train):
                try:
                    m = LogisticRegression(
                        C=S4_LR_C, solver="liblinear", max_iter=S4_LR_MAX_ITER
                    )
                    m.fit(Z_oof_i[tr], y_train[tr])
                    honest_oof[val] = m.predict_proba(Z_oof_i[val])[:, 1]
                except Exception:
                    pass
        out["SuperLearner_LR"] = {
            **_combine_metrics(sl_test, y_train, y_test, honest_oof),
            "weights": ";".join(
                f"{names[i]}:{lr.coef_.ravel()[i]:.3f}" for i in range(len(names))
            ),
        }
    except Exception as ex:
        Logger.Error("SuperLearner LR failed", ex=ex)
        out["SuperLearner_LR"] = _combine_metrics(
            np.full(len(y_test), np.nan), y_train, y_test
        )

    # Fixed 0.5*S4 + 0.5*S5 blend.
    s4 = base_results.get("Strategy4_LRStacking")
    s5 = base_results.get("Strategy5_NNLSWeightedEnsemble")
    if s4 is not None and s5 is not None:
        blend_test = 0.5 * s4["test_proba"] + 0.5 * s5["test_proba"]
        blend_oof = 0.5 * s4["oof_proba"] + 0.5 * s5["oof_proba"]
        out["Blend_S4_S5"] = {
            **_combine_metrics(blend_test, y_train, y_test, blend_oof),
            "selected_subset": "Strategy4_LRStacking+Strategy5_NNLSWeightedEnsemble",
        }
    else:
        out["Blend_S4_S5"] = _combine_metrics(
            np.full(len(y_test), np.nan), y_train, y_test
        )
    return out


def _strategy1_best_file_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    file_paths: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
    oof_per_file: Optional[List[Tuple[np.ndarray, float]]] = None,
) -> Dict:
    """Pick the file with the highest inner-CV AUC and evaluate on outer-test."""
    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]

    if oof_per_file is None:
        oof_per_file = _compute_per_file_oof_proba(
            master_df, original_cols, per_file_gen_cols, target_col,
            train_idx, n_workers,
        )

    train_scores = [auc for _, auc in oof_per_file]
    valid = [(i, s) for i, s in enumerate(train_scores) if not np.isnan(s)]
    if not valid:
        return {
            "test_auc": float("nan"),
            "test_accuracy": float("nan"),
            "test_f1": float("nan"),
            "selected_file": None,
            "train_auc": float("nan"),
        }
    best_i, best_train_auc = max(valid, key=lambda t: t[1])
    best_gen_cols = per_file_gen_cols[best_i]
    test_metrics = _evaluate_on_holdout(
        train_df, test_df, original_cols + best_gen_cols, target_col
    )
    return {
        "test_auc": test_metrics.auc,
        "test_accuracy": test_metrics.accuracy,
        "test_f1": test_metrics.f1,
        "selected_file": os.path.basename(file_paths[best_i]),
        "train_auc": float(best_train_auc),
    }


def _strategy2_feature_selection_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    all_gen_cols: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
) -> Dict:
    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]

    feature_pool = original_cols + all_gen_cols
    X_train = train_df[feature_pool]
    y_train = train_df[target_col].to_numpy()

    # Step 1: one XGBoost fit on the full pool -> importance ranking.
    ranked: List[str] = list(feature_pool)
    try:
        ranker = _SklearnClassifierAdapter(
            n_jobs=(1 if _FORCE_CLASSIFIER_SINGLE_THREAD else n_workers),
            feature_names=feature_pool,
        )
        ranker.fit(X_train, y_train)
        importances = ranker.feature_importances_
        if len(importances) != len(feature_pool):
            raise ValueError(
                f"Importance length {len(importances)} does not match "
                f"feature pool size {len(feature_pool)}"
            )
        order = np.argsort(importances)[::-1]
        ranked = [feature_pool[i] for i in order]
    except Exception as ex:
        Logger.Error(
            f"Importance ranking failed (pool={len(feature_pool)}); using unranked pool",
            ex=ex,
        )

    # Step 2: K-grid CV over importance-ranked prefixes (+ original_cols).
    # For each K, build the candidate set as the top-K ranked features unioned
    # with original_cols, and score it with inner CV. Pick the best K.
    pool_size = len(ranked)
    k_grid = sorted({min(k, pool_size) for k in S2_K_CANDIDATES if k > 0})

    def _candidate_for_k(k: int) -> List[str]:
        top_k = ranked[:k]
        # Always include originals so we cannot regress below baseline.
        cols = list(top_k)
        seen = set(cols)
        for c in original_cols:
            if c not in seen:
                cols.append(c)
                seen.add(c)
        return cols

    def _score_k(k: int) -> Tuple[int, float, List[str]]:
        cols = _candidate_for_k(k)
        m = _calculate_metrics_for_columns(
            train_df, cols, target_col,
            classifier_n_jobs=_classifier_n_jobs(n_workers),
        )
        return k, m.auc, cols

    k_results: List[Tuple[int, float, List[str]]] = []
    if n_workers > 1 and len(k_grid) > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(k_grid))) as ex:
            k_results = list(ex.map(_score_k, k_grid))
    else:
        k_results = [_score_k(k) for k in k_grid]

    valid = [(k, auc, cols) for k, auc, cols in k_results
             if auc is not None and not np.isnan(auc)]
    if valid:
        best_k, best_cv_auc, selected = max(valid, key=lambda t: t[1])
    else:
        best_k, best_cv_auc, selected = (
            len(original_cols), float("nan"), list(original_cols)
        )

    if not selected:
        selected = list(original_cols)

    test_metrics = _evaluate_on_holdout(
        train_df, test_df, selected, target_col
    )
    return {
        "test_auc": test_metrics.auc,
        "test_accuracy": test_metrics.accuracy,
        "test_f1": test_metrics.f1,
        "num_selected": len(selected),
        "num_selected_generated": len([c for c in selected if c in all_gen_cols]),
        "best_k": best_k,
        "best_inner_cv_auc": best_cv_auc,
        "selected_features": ";".join(selected),
    }


def _strategy3_topk_ensemble_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    file_paths: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
    oof_per_file: Optional[List[Tuple[np.ndarray, float]]] = None,
) -> Dict:
    """
    Top-K file probability ensemble.

    Ranks files by per-file inner-CV AUC on outer-train. For each K in
    ``S3_K_CANDIDATES`` the K-best files' OOF probabilities are averaged and
    the ensemble AUC is computed - this is cheap because OOF arrays are
    already in hand. The K with the highest inner-CV ensemble AUC is picked,
    then those K files' classifiers are *refit on the full outer-train rows*
    and their predicted probabilities on outer-test are averaged for the
    final score.
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]
    y_train = master_df.iloc[train_idx][target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    if oof_per_file is None:
        oof_per_file = _compute_per_file_oof_proba(
            master_df, original_cols, per_file_gen_cols, target_col,
            train_idx, n_workers,
        )

    file_aucs = np.array([auc for _, auc in oof_per_file], dtype=float)
    if not np.isfinite(file_aucs).any():
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "best_k": None,
            "best_inner_cv_auc": float("nan"), "selected_files": "",
        }

    order = np.argsort(-np.where(np.isfinite(file_aucs), file_aucs, -np.inf))

    n_files = len(per_file_gen_cols)
    k_grid = sorted({min(k, n_files) for k in S3_K_CANDIDATES if k > 0})

    # Pick K via inner-CV ensemble AUC over OOF probas (free averaging).
    best_k, best_inner_auc = k_grid[0], -np.inf
    for k in k_grid:
        top = order[:k]
        stack = np.vstack([oof_per_file[i][0] for i in top])
        ens = np.nanmean(stack, axis=0)
        mask = ~np.isnan(ens)
        if mask.sum() == 0:
            continue
        try:
            auc = float(roc_auc_score(y_train[mask], ens[mask]))
        except Exception:
            continue
        if auc > best_inner_auc:
            best_inner_auc, best_k = auc, int(k)

    top_files = [int(i) for i in order[:best_k].tolist()]

    # Refit each chosen file on the full outer-train and predict outer-test.
    def fit_and_predict_test(i: int) -> Optional[np.ndarray]:
        feats_with_target = original_cols + per_file_gen_cols[i] + [target_col]
        try:
            cls = ClassifierFactory.create(n_jobs=_classifier_n_jobs(n_workers))
            cls.buildClassifier(train_df[feats_with_target].copy())
            info = cls.evaluateClassifier(test_df[feats_with_target].copy())
            return info.scoreDistPerInstance[:, 1]
        except Exception as ex:
            Logger.Error(f"Strategy 3 refit failed for file index {i}", ex=ex)
            return None

    if n_workers > 1 and best_k > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, best_k)) as ex:
            probas = list(ex.map(fit_and_predict_test, top_files))
    else:
        probas = [fit_and_predict_test(i) for i in top_files]
    probas = [p for p in probas if p is not None]

    selected_files_str = ";".join(
        os.path.basename(file_paths[i]) for i in top_files
    )
    if not probas:
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "best_k": int(best_k),
            "best_inner_cv_auc": float(best_inner_auc),
            "selected_files": selected_files_str,
        }

    ens = np.mean(np.vstack(probas), axis=0)
    try:
        test_auc = float(roc_auc_score(y_test, ens))
    except Exception:
        test_auc = float("nan")

    # Accuracy/F1 from a 0.5-threshold majority-class decision.
    try:
        classes = np.unique(y_train)
        if len(classes) == 2:
            preds_lbl = np.where(ens >= 0.5, classes[1], classes[0])
        else:
            preds_lbl = (ens >= 0.5).astype(int)
        test_acc = float(accuracy_score(y_test, preds_lbl))
        test_f1 = float(f1_score(y_test, preds_lbl, average="weighted"))
    except Exception:
        test_acc, test_f1 = float("nan"), float("nan")

    return {
        "test_auc": test_auc,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "best_k": int(best_k),
        "best_inner_cv_auc": float(best_inner_auc),
        "selected_files": selected_files_str,
    }


def _caruana_select(
    oof_matrix: np.ndarray,
    y_train: np.ndarray,
    eligible_mask: np.ndarray,
    max_iters: int = S3_5_CARUANA_MAX_ITERS,
    tol: float = S3_5_CARUANA_TOL,
) -> Dict[int, int]:
    """
    Caruana ensemble selection *with replacement* over an OOF matrix of shape
    ``(F, N_train)``. Returns ``{file_idx: pick_count}``; implicit weights
    are ``count / total_picks``. Selection greedily maximises ROC-AUC of the
    running unweighted mean of the picked rows.
    """
    eligible_idx = np.where(eligible_mask)[0]
    if eligible_idx.size == 0:
        return {}

    # Seed with the single best file by AUC.
    best_seed, best_seed_auc = -1, -np.inf
    for i in eligible_idx:
        a = _safe_auc(y_train, oof_matrix[i])
        if a > best_seed_auc:
            best_seed, best_seed_auc = int(i), a
    if best_seed < 0:
        return {}

    counts: Dict[int, int] = {best_seed: 1}
    running_sum = oof_matrix[best_seed].astype(float).copy()
    running_n = 1
    best_auc = best_seed_auc

    for _ in range(max_iters - 1):
        best_idx, best_cand_auc = -1, -np.inf
        for i in eligible_idx:
            ens = (running_sum + oof_matrix[i]) / (running_n + 1)
            a = _safe_auc(y_train, ens)
            if a > best_cand_auc:
                best_cand_auc, best_idx = a, int(i)
        if best_idx < 0 or best_cand_auc <= best_auc + tol:
            break
        counts[best_idx] = counts.get(best_idx, 0) + 1
        running_sum += oof_matrix[best_idx]
        running_n += 1
        best_auc = best_cand_auc
    return counts


def _strategy3_5_caruana_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    file_paths: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
    oof_per_file: List[Tuple[np.ndarray, float]],
    baseline_train_auc: float,
) -> Dict:
    """
    Caruana greedy ensemble selection (with replacement) over rank-averaged
    OOF probabilities. Files below the originals-only baseline are filtered
    out. Final per-file weights are ``pick_count / total_picks``; each
    picked file is refit once on the full outer-train and its rank-
    normalised outer-test probas are weighted-averaged.
    """
    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]
    y_train = train_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    file_aucs = np.array([auc for _, auc in oof_per_file], dtype=float)
    eligible = _eligible_files_mask(file_aucs, baseline_train_auc)
    if not eligible.any():
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "num_unique_picked": 0,
            "ensemble_size": 0, "selected_files_with_weights": "",
            "best_inner_cv_auc": float("nan"),
            "num_eligible_files": 0,
        }

    # Rank-normalise each OOF row so Caruana mixes rank-scores rather than
    # raw (possibly mis-calibrated) probabilities.
    ranked = np.vstack([_rank_normalize(arr) for arr, _ in oof_per_file])
    counts = _caruana_select(ranked, y_train, eligible)
    if not counts:
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "num_unique_picked": 0,
            "ensemble_size": 0, "selected_files_with_weights": "",
            "best_inner_cv_auc": float("nan"),
            "num_eligible_files": int(eligible.sum()),
        }

    total = sum(counts.values())
    weights = {i: c / total for i, c in counts.items()}

    # OOF ensemble AUC at the chosen weights (for reporting / sanity check).
    oof_ensemble = np.zeros_like(next(iter(oof_per_file))[0], dtype=float)
    for i, w in weights.items():
        oof_ensemble += w * ranked[i]
    inner_cv_auc = _safe_auc(y_train, oof_ensemble)

    # Refit only the unique picked files on outer-train.
    test_probas = _refit_files_on_train_predict_test(
        list(weights.keys()), master_df, original_cols, per_file_gen_cols,
        target_col, train_idx, test_idx, n_workers,
    )
    if not test_probas:
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "num_unique_picked": len(weights),
            "ensemble_size": total,
            "selected_files_with_weights": "",
            "best_inner_cv_auc": float(inner_cv_auc),
            "num_eligible_files": int(eligible.sum()),
        }

    # Weighted average of rank-normalised outer-test probas (consistent with
    # how Caruana selected the OOF ensemble).
    weighted = np.zeros(len(y_test), dtype=float)
    weight_used = 0.0
    for i, w in weights.items():
        proba = test_probas.get(i)
        if proba is None:
            continue
        weighted += w * _rank_normalize(proba)
        weight_used += w
    if weight_used > 0:
        weighted /= weight_used

    auc, acc, f1v = _ensemble_metrics(weighted, y_train, y_test)
    selected_str = ";".join(
        f"{os.path.basename(file_paths[i])}:{w:.3f}"
        for i, w in sorted(weights.items(), key=lambda kv: -kv[1])
    )
    return {
        "test_auc": auc, "test_accuracy": acc, "test_f1": f1v,
        "num_unique_picked": len(weights),
        "ensemble_size": total,
        "selected_files_with_weights": selected_str,
        "best_inner_cv_auc": float(inner_cv_auc),
        "num_eligible_files": int(eligible.sum()),
    }


def _strategy4_lr_stacking_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    file_paths: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
    oof_per_file: List[Tuple[np.ndarray, float]],
    baseline_train_auc: float,
) -> Dict:
    """
    Logistic Regression stacking over per-file OOF probabilities.

    A second-level L2-regularised LR is fit on ``M_oof = [oof_f1, oof_f2, ...]``
    -> y_train using only eligible (>= baseline) files. To score outer-test
    each eligible file is refit on the full outer-train and its outer-test
    probabilities are stacked into ``M_test``, which the LR maps to a single
    score column.
    """
    from sklearn.linear_model import LogisticRegression

    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]
    y_train = train_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    file_aucs = np.array([auc for _, auc in oof_per_file], dtype=float)
    eligible = _eligible_files_mask(file_aucs, baseline_train_auc)
    eligible_idx: List[int] = [int(i) for i in np.where(eligible)[0]]
    if not eligible_idx:
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "num_eligible_files": 0,
            "mean_abs_coef": float("nan"), "lr_intercept": float("nan"),
            "best_inner_cv_auc": float("nan"),
        }

    M_train = np.vstack([oof_per_file[i][0] for i in eligible_idx]).T
    # NaN-impute with the marginal prior so a missing inner fold does not
    # poison the LR fit.
    nan_mean = np.nanmean(M_train) if np.isnan(M_train).any() else 0.5
    M_train = np.nan_to_num(M_train, nan=nan_mean)

    try:
        lr = LogisticRegression(
            l1_ratio=0, C=S4_LR_C, solver="liblinear",
            max_iter=S4_LR_MAX_ITER,
        )
        lr.fit(M_train, y_train)
    except Exception as ex:
        Logger.Error("Strategy 4 LR-stacking fit failed", ex=ex)
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"),
            "num_eligible_files": len(eligible_idx),
            "mean_abs_coef": float("nan"), "lr_intercept": float("nan"),
            "best_inner_cv_auc": float("nan"),
        }

    inner_cv_auc = _safe_auc(y_train, lr.predict_proba(M_train)[:, 1])

    test_probas = _refit_files_on_train_predict_test(
        eligible_idx, master_df, original_cols, per_file_gen_cols,
        target_col, train_idx, test_idx, n_workers,
    )
    # Build M_test in the same column order as M_train; impute NaN for any
    # file whose outer-train refit failed.
    M_test = np.full((len(y_test), len(eligible_idx)), nan_mean, dtype=float)
    for ci, i in enumerate(eligible_idx):
        proba = test_probas.get(i)
        if proba is not None:
            M_test[:, ci] = proba

    try:
        test_proba = lr.predict_proba(M_test)[:, 1]
    except Exception as ex:
        Logger.Error("Strategy 4 LR-stacking predict failed", ex=ex)
        test_proba = np.full(len(y_test), float("nan"))

    auc, acc, f1v = _ensemble_metrics(test_proba, y_train, y_test)
    coefs = lr.coef_.ravel().tolist()
    return {
        "test_auc": auc, "test_accuracy": acc, "test_f1": f1v,
        "num_eligible_files": len(eligible_idx),
        "num_refits_succeeded": sum(1 for i in eligible_idx if i in test_probas),
        "mean_abs_coef": float(np.mean(np.abs(coefs))),
        "lr_intercept": float(lr.intercept_[0]),
        "best_inner_cv_auc": float(inner_cv_auc),
    }


def _strategy5_nnls_one_fold(
    master_df: pd.DataFrame,
    original_cols: List[str],
    per_file_gen_cols: List[List[str]],
    file_paths: List[str],
    target_col: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
    oof_per_file: List[Tuple[np.ndarray, float]],
    baseline_train_auc: float,
) -> Dict:
    """
    NNLS-weighted ensemble: solve ``min_w ||M_oof @ w - y||`` with
    ``w >= 0``, normalise ``w`` to sum to 1, then weight each file's outer-
    test probabilities by its corresponding component.
    """
    from scipy.optimize import nnls

    train_df = master_df.iloc[train_idx]
    test_df = master_df.iloc[test_idx]
    y_train = train_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    file_aucs = np.array([auc for _, auc in oof_per_file], dtype=float)
    eligible = _eligible_files_mask(file_aucs, baseline_train_auc)
    eligible_idx: List[int] = [int(i) for i in np.where(eligible)[0]]
    if not eligible_idx:
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"), "num_eligible_files": 0,
            "num_nonzero_weights": 0,
            "selected_files_with_weights": "",
            "best_inner_cv_auc": float("nan"),
        }

    M_train = np.vstack([oof_per_file[i][0] for i in eligible_idx]).T
    nan_mean = np.nanmean(M_train) if np.isnan(M_train).any() else 0.5
    M_train = np.nan_to_num(M_train, nan=nan_mean)
    y_train_f = y_train.astype(float)

    try:
        w, _ = nnls(M_train, y_train_f)
    except Exception as ex:
        Logger.Error("Strategy 5 NNLS solve failed", ex=ex)
        return {
            "test_auc": float("nan"), "test_accuracy": float("nan"),
            "test_f1": float("nan"),
            "num_eligible_files": len(eligible_idx),
            "num_nonzero_weights": 0,
            "selected_files_with_weights": "",
            "best_inner_cv_auc": float("nan"),
        }
    w_sum = float(w.sum())
    if w_sum <= 0:
        # Degenerate: NNLS sent everything to zero. Fall back to uniform mean
        # over eligible files.
        w = np.ones_like(w)
        w_sum = float(w.sum())
    w_norm = w / w_sum

    inner_cv_auc = _safe_auc(y_train, M_train @ w_norm)

    test_probas = _refit_files_on_train_predict_test(
        eligible_idx, master_df, original_cols, per_file_gen_cols,
        target_col, train_idx, test_idx, n_workers,
    )
    weighted = np.zeros(len(y_test), dtype=float)
    weight_used = 0.0
    for ci, i in enumerate(eligible_idx):
        if w_norm[ci] <= 0:
            continue
        proba = test_probas.get(i)
        if proba is None:
            continue
        weighted += w_norm[ci] * proba
        weight_used += w_norm[ci]
    if weight_used > 0:
        weighted /= weight_used
    else:
        weighted[:] = np.nan

    auc, acc, f1v = _ensemble_metrics(weighted, y_train, y_test)
    nonzero_pairs = sorted(
        [(i, w_norm[ci]) for ci, i in enumerate(eligible_idx) if w_norm[ci] > 0],
        key=lambda kv: -kv[1],
    )
    selected_str = ";".join(
        f"{os.path.basename(file_paths[i])}:{w:.3f}" for i, w in nonzero_pairs
    )
    return {
        "test_auc": auc, "test_accuracy": acc, "test_f1": f1v,
        "num_eligible_files": len(eligible_idx),
        "num_nonzero_weights": len(nonzero_pairs),
        "selected_files_with_weights": selected_str,
        "best_inner_cv_auc": float(inner_cv_auc),
    }


# Base strategies actually run per fold (1, 2 and 3.5 stay disabled: poor
# results / save compute). The oracle and regret are measured over this set.
BASE_STRATEGY_NAMES: Tuple[str, ...] = (
    # "Strategy1_BestFile",
    # "Strategy2_FeatureSelection",
    "Strategy3_TopKEnsemble",
    # "Strategy3_5_CaruanaEnsemble",
    "Strategy4_LRStacking",
    "Strategy5_NNLSWeightedEnsemble",
)

# Every strategy that gets its own aggregated sheet (base + combining).
STRATEGY_NAMES: Tuple[str, ...] = BASE_STRATEGY_NAMES + (
    COMBINING_STRATEGY_NAMES if ENABLE_COMBINING else ()
)


class _DatasetContext:
    """Everything needed to score one dataset, shared across its outer folds.

    Built once per dataset by ``_prepare_dataset`` (the PKL-loading / master-
    frame work) so the individual ``(dataset, fold)`` tasks can be scheduled
    independently on a shared pool.
    """

    def __init__(
        self,
        dataset_name: str,
        file_paths: List[str],
        master_df: pd.DataFrame,
        original_cols: List[str],
        per_file_gen_cols: List[List[str]],
        all_gen_cols: List[str],
        target_col: str,
        initial_metrics: MetricsResult,
        folds: List[Tuple[np.ndarray, np.ndarray]],
    ):
        self.dataset_name = dataset_name
        self.file_paths = file_paths
        self.master_df = master_df
        self.original_cols = original_cols
        self.per_file_gen_cols = per_file_gen_cols
        self.all_gen_cols = all_gen_cols
        self.target_col = target_col
        self.initial_metrics = initial_metrics
        self.folds = folds


def _prepare_dataset(
    dataset_name: str, file_paths: List[str], n_workers: int
) -> _DatasetContext:
    """Load the dataset's PKL files, build the master frame and the outer-fold
    splits. This is the (mostly IO-bound) per-dataset setup that runs once
    before the per-fold tasks are scheduled."""
    Logger.Log(
        f"\n--- Preparing dataset '{dataset_name}': {len(file_paths)} PKL files ---"
    )
    master_df, original_cols, per_file_gen_cols, target_col = _build_dataset_master_df(
        file_paths
    )

    all_gen_cols: List[str] = []
    seen: set = set()
    for cols in per_file_gen_cols:
        for c in cols:
            if c not in seen:
                seen.add(c)
                all_gen_cols.append(c)

    y_all = master_df[target_col].to_numpy()
    skf = StratifiedKFold(
        n_splits=OUTER_N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    folds = [
        (train_idx, test_idx)
        for train_idx, test_idx in skf.split(np.zeros(len(master_df)), y_all)
    ]

    initial_metrics = _calculate_metrics_for_columns(
        master_df, original_cols, target_col,
        classifier_n_jobs=_classifier_n_jobs(n_workers),
    )

    return _DatasetContext(
        dataset_name, file_paths, master_df, original_cols, per_file_gen_cols,
        all_gen_cols, target_col, initial_metrics, folds,
    )


def _process_one_fold(
    ctx: _DatasetContext,
    fold_i: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_workers: int,
) -> Dict[str, Dict]:
    """Score every strategy on a single outer fold of one dataset.

    ``n_workers`` is the *inner* (per-file) parallelism budget for this fold;
    the fold itself may already be running concurrently with other folds on a
    higher-level pool (see ``select_best_columns``).
    """
    master_df = ctx.master_df
    original_cols = ctx.original_cols
    per_file_gen_cols = ctx.per_file_gen_cols
    file_paths = ctx.file_paths
    target_col = ctx.target_col

    print(f"[{ctx.dataset_name}] Processing fold {fold_i} with {len(train_idx)} train and {len(test_idx)} test rows")
    y_train = master_df.iloc[train_idx][target_col].to_numpy()
    y_test = master_df.iloc[test_idx][target_col].to_numpy()
    n_rows = len(master_df)

    seeds = INNER_CV_SEEDS if ENABLE_MULTISEED else (RANDOM_STATE,)

    # --- Per-file inner-CV OOF, optionally repeated per seed. The first seed's
    # OOF feeds the legacy/test path; multi-seed OOF is averaged for the honest
    # selection signal.
    oof_per_file_by_seed: List[List[Tuple[np.ndarray, float]]] = [
        _compute_per_file_oof_proba(
            master_df, original_cols, per_file_gen_cols, target_col,
            train_idx, n_workers, seed=s,
        )
        for s in seeds
    ]
    oof_per_file = oof_per_file_by_seed[0]

    # Originals-only inner-CV AUC on outer-train, for ensemble eligibility
    # filtering (strategies 4 / 5).
    baseline_train = _calculate_metrics_for_columns(
        master_df.iloc[train_idx], original_cols, target_col,
        classifier_n_jobs=_classifier_n_jobs(n_workers),
    )
    baseline_train_auc = (
        float(baseline_train.auc) if baseline_train is not None
        else float("nan")
    )

    n_files = len(per_file_gen_cols)

    # Build the per-seed OOF matrix (n_train, F). For multi-seed the matrices
    # share the file/column order; the honest signal averages across seeds
    # inside ``_score_strategy``.
    def _oof_matrix(per_file: List[Tuple[np.ndarray, float]]) -> np.ndarray:
        return np.vstack([arr for arr, _ in per_file]).T

    M_oof = _oof_matrix(oof_per_file)

    # --- Shared test-refit cache: refit every file ONCE on the full outer-train
    # and predict outer-test, instead of each strategy refitting overlapping
    # files. This funds the (base-fit-free) meta-CV / combining work.
    refit_dict = _refit_files_on_train_predict_test(
        list(range(n_files)), master_df, original_cols, per_file_gen_cols,
        target_col, train_idx, test_idx, n_workers,
    )
    M_test = np.full((len(test_idx), n_files), np.nan, dtype=float)
    for i, arr in refit_dict.items():
        if arr is not None and len(arr) == len(test_idx):
            M_test[:, i] = arr

    # Optional cross-fitted per-file calibration (ensemble-level effect only).
    M_oof_cal, M_test_cal = _calibrate_matrix_crossfit(
        M_oof, y_train, M_test.copy(), CALIBRATION_MODE
    )
    # For multi-seed honest OOF, average M_oof across seeds (calibrated).
    if len(oof_per_file_by_seed) > 1:
        cal_seed_mats = []
        for per_file in oof_per_file_by_seed:
            mm = _oof_matrix(per_file)
            mm_cal, _ = _calibrate_matrix_crossfit(
                mm, y_train, mm.copy(), CALIBRATION_MODE
            )
            cal_seed_mats.append(mm_cal)
    else:
        cal_seed_mats = [M_oof_cal]

    base_results: Dict[str, Dict] = {}
    for name in BASE_STRATEGY_NAMES:
        combiner = _BASE_COMBINERS[name]
        # Honest OOF per seed uses each seed's calibrated OOF matrix.
        res = _score_strategy_multiseed(
            combiner, cal_seed_mats, M_test_cal, y_train, y_test,
            baseline_train_auc,
        )
        # Attach legacy / human-readable reporting fields.
        _attach_legacy_fields(name, res, file_paths, M_test_cal)
        base_results[name] = res

    out: Dict[str, Dict] = {name: base_results[name] for name in BASE_STRATEGY_NAMES}

    # --- Combining strategies (ensemble of strategies).
    if ENABLE_COMBINING:
        out.update(_combine_strategies(base_results, y_train, y_test))

    # --- Honest meta-selection + oracle / regret.
    if ENABLE_META_SELECTION:
        oracle_auc = float(
            np.nanmax(
                [base_results[n]["test_auc"] for n in BASE_STRATEGY_NAMES]
            )
        ) if base_results else float("nan")
        selection = _meta_select_one_fold(base_results, y_train, oracle_auc)
        out["__meta__"] = {
            "oracle_max_test_auc": oracle_auc,
            "n_rows": n_rows,
            "selection": selection,
        }

    # Drop the large probability vectors before returning (they are only needed
    # within this fold for selection / combining).
    for name in BASE_STRATEGY_NAMES:
        out[name].pop("oof_proba", None)
        out[name].pop("test_proba", None)
        out[name].pop("params", None)
        out[name].pop("per_seed_honest_auc", None)
        out[name].pop("oof_fold_aucs", None)
    return out


def _score_strategy_multiseed(
    combiner, oof_mats: List[np.ndarray], M_test: np.ndarray,
    y_train: np.ndarray, y_test: np.ndarray, baseline_auc: float,
) -> Dict:
    """Wrap ``_score_strategy`` across seeds. The test prediction uses the first
    seed's OOF matrix (fit on full outer-train); the honest OOF AUC averages
    across seeds for stability."""
    # Primary seed drives the legacy / test path.
    res = _score_strategy(
        combiner, oof_mats[0], M_test, y_train, y_test, baseline_auc,
        seeds=(RANDOM_STATE,),
    )
    if len(oof_mats) > 1:
        # Honest OOF per additional seed (no test refits needed).
        per_seed = [res["honest_oof_auc"]]
        oof_acc = [res["oof_proba"]]
        for mm in oof_mats[1:]:
            oof_s, _ = _honest_oof(combiner, mm, y_train, baseline_auc)
            per_seed.append(_safe_auc(y_train, oof_s))
            oof_acc.append(oof_s)
        res["per_seed_honest_auc"] = per_seed
        res["oof_proba"] = np.nanmean(np.vstack(oof_acc), axis=0)
        res["honest_oof_auc"] = _safe_auc(y_train, res["oof_proba"])
    return res


def _attach_legacy_fields(
    name: str, res: Dict, file_paths: List[str], M_test: np.ndarray,
) -> None:
    """Add backward-compatible, strategy-specific reporting fields derived from
    the combiner params, so existing XLSX readers keep working."""
    params = res.get("params", {})
    if name == "Strategy3_TopKEnsemble":
        sel = params.get("selected", [])
        res["best_k"] = params.get("best_k", len(sel))
        res["selected_files"] = ";".join(
            os.path.basename(file_paths[i]) for i in sel
        )
    elif name == "Strategy4_LRStacking":
        elig = params.get("eligible", [])
        res["num_eligible_files"] = len(elig)
        res["num_refits_succeeded"] = int(
            sum(1 for i in elig if np.isfinite(M_test[:, i]).any())
        )
        res["mean_abs_coef"] = params.get("mean_abs_coef", float("nan"))
        res["lr_intercept"] = params.get("intercept", float("nan"))
    elif name == "Strategy5_NNLSWeightedEnsemble":
        elig = params.get("eligible", [])
        weights = params.get("weights", {})
        res["num_eligible_files"] = len(elig)
        res["num_nonzero_weights"] = params.get("num_nonzero", len(weights))
        res["selected_files_with_weights"] = ";".join(
            f"{os.path.basename(file_paths[i])}:{w:.3f}"
            for i, w in sorted(weights.items(), key=lambda kv: -kv[1])
        )


def _aggregate_dataset(
    ctx: _DatasetContext, fold_results: List[Dict[str, Dict]]
) -> Dict[str, Dict]:
    """Aggregate per-fold strategy rows into one summary row per strategy."""
    dataset_name = ctx.dataset_name
    file_paths = ctx.file_paths
    all_gen_cols = ctx.all_gen_cols
    initial_metrics = ctx.initial_metrics

    # Transpose list-of-folds (strategy -> row) into strategy -> list-of-folds.
    per_fold: Dict[str, List[Dict]] = {name: [] for name in STRATEGY_NAMES}
    for fold_row in fold_results:
        for name in STRATEGY_NAMES:
            if name in fold_row:
                per_fold[name].append(fold_row[name])

    def _mean_inner(rows: List[Dict], key: str) -> float:
        vals = [
            r.get(key, float("nan")) for r in rows
            if r.get(key) is not None
        ]
        return float(np.nanmean(vals)) if vals else float("nan")

    def _agg(rows: List[Dict], key: str) -> Tuple[float, float]:
        vals = np.asarray(
            [
                r[key] for r in rows
                if r.get(key) is not None
                and not (isinstance(r[key], float) and np.isnan(r[key]))
            ],
            dtype=float,
        )
        if vals.size == 0:
            return float("nan"), float("nan")
        return float(vals.mean()), float(vals.std())

    def _join(rows: List[Dict], key: str) -> str:
        return ";".join(str(r.get(key)) for r in rows)

    initial_auc = initial_metrics.auc
    initial_row = {
        "num_files": len(file_paths),
        "num_generated_pool": len(all_gen_cols),
        "initial_auc": initial_auc,
        "initial_accuracy": initial_metrics.accuracy,
        "initial_f1": initial_metrics.f1,
    }

    def _base_row(rows: List[Dict]) -> Dict:
        auc_mean, auc_std = _agg(rows, "test_auc")
        acc_mean, _ = _agg(rows, "test_accuracy")
        f1_mean, _ = _agg(rows, "test_f1")
        return {
            "dataset_name": dataset_name,
            **initial_row,
            "mean_test_auc": auc_mean,
            "std_test_auc": auc_std,
            "mean_test_accuracy": acc_mean,
            "mean_test_f1": f1_mean,
            "mean_rre_pct": (
                (auc_mean - initial_auc) / initial_auc * 100
                if initial_auc and not np.isnan(initial_auc) and initial_auc != 0
                else float("nan")
            ),
        }

    out: Dict[str, Dict] = {}

    # Strategies 1, 2 and 3.5 are disabled (see STRATEGY_NAMES).
    # s1_rows = per_fold["Strategy1_BestFile"]
    # out["Strategy1_BestFile"] = {
    #     **_base_row(s1_rows),
    #     "selected_file_per_fold": _join(s1_rows, "selected_file"),
    # }

    # s2_rows = per_fold["Strategy2_FeatureSelection"]
    # out["Strategy2_FeatureSelection"] = {
    #     **_base_row(s2_rows),
    #     "num_selected_per_fold": _join(s2_rows, "num_selected"),
    #     "num_selected_generated_per_fold": _join(s2_rows, "num_selected_generated"),
    #     "best_k_per_fold": _join(s2_rows, "best_k"),
    #     "mean_best_inner_cv_auc": float(
    #         np.nanmean(
    #             [r.get("best_inner_cv_auc", float("nan")) for r in s2_rows]
    #         )
    #     ),
    # }

    s3_rows = per_fold["Strategy3_TopKEnsemble"]
    out["Strategy3_TopKEnsemble"] = {
        **_base_row(s3_rows),
        "best_k_per_fold": _join(s3_rows, "best_k"),
        "selected_files_per_fold": _join(s3_rows, "selected_files"),
        "mean_best_inner_cv_auc": _mean_inner(s3_rows, "best_inner_cv_auc"),
        "mean_honest_oof_auc": _mean_inner(s3_rows, "honest_oof_auc"),
    }

    # s35_rows = per_fold["Strategy3_5_CaruanaEnsemble"]
    # out["Strategy3_5_CaruanaEnsemble"] = {
    #     **_base_row(s35_rows),
    #     "num_unique_picked_per_fold": _join(s35_rows, "num_unique_picked"),
    #     "ensemble_size_per_fold": _join(s35_rows, "ensemble_size"),
    #     "num_eligible_files_per_fold": _join(s35_rows, "num_eligible_files"),
    #     "mean_best_inner_cv_auc": float(
    #         np.nanmean(
    #             [r.get("best_inner_cv_auc", float("nan")) for r in s35_rows]
    #         )
    #     ),
    #     "selected_files_with_weights_per_fold": _join(
    #         s35_rows, "selected_files_with_weights"
    #     ),
    # }

    s4_rows = per_fold["Strategy4_LRStacking"]
    out["Strategy4_LRStacking"] = {
        **_base_row(s4_rows),
        "num_eligible_files_per_fold": _join(s4_rows, "num_eligible_files"),
        "num_refits_succeeded_per_fold": _join(s4_rows, "num_refits_succeeded"),
        "mean_abs_coef_per_fold": _join(s4_rows, "mean_abs_coef"),
        "mean_best_inner_cv_auc": _mean_inner(s4_rows, "best_inner_cv_auc"),
        "mean_honest_oof_auc": _mean_inner(s4_rows, "honest_oof_auc"),
    }

    s5_rows = per_fold["Strategy5_NNLSWeightedEnsemble"]
    out["Strategy5_NNLSWeightedEnsemble"] = {
        **_base_row(s5_rows),
        "num_eligible_files_per_fold": _join(s5_rows, "num_eligible_files"),
        "num_nonzero_weights_per_fold": _join(s5_rows, "num_nonzero_weights"),
        "mean_best_inner_cv_auc": _mean_inner(s5_rows, "best_inner_cv_auc"),
        "mean_honest_oof_auc": _mean_inner(s5_rows, "honest_oof_auc"),
        "selected_files_with_weights_per_fold": _join(
            s5_rows, "selected_files_with_weights"
        ),
    }

    # --- Combining strategies (ensemble of strategies).
    for cname in COMBINING_STRATEGY_NAMES:
        if cname not in per_fold:
            continue
        crows = per_fold[cname]
        if not crows:
            continue
        out[cname] = {
            **_base_row(crows),
            "mean_best_inner_cv_auc": _mean_inner(crows, "best_inner_cv_auc"),
            "mean_honest_oof_auc": _mean_inner(crows, "honest_oof_auc"),
            "selected_subset_per_fold": _join(crows, "selected_subset"),
            "weights_per_fold": _join(crows, "weights"),
        }

    # --- Meta-selection rows (one per selection criterion) + oracle / regret.
    out["__meta_rows__"] = _aggregate_meta_selection(dataset_name, fold_results)

    return out


def _aggregate_meta_selection(
    dataset_name: str, fold_results: List[Dict[str, Dict]]
) -> List[Dict]:
    """Build one summary row per selection criterion across the dataset's folds:
    mean selected test AUC, mean regret vs oracle, and the per-fold / modal
    selected strategy."""
    metas = [fr["__meta__"] for fr in fold_results if "__meta__" in fr]
    if not metas:
        return []

    oracle_vals = [m.get("oracle_max_test_auc", float("nan")) for m in metas]
    oracle_mean = float(np.nanmean(oracle_vals)) if oracle_vals else float("nan")
    n_rows = int(metas[0].get("n_rows", 0)) if metas else 0

    rows: List[Dict] = []
    for crit in SELECTION_CRITERIA:
        sels = [m["selection"].get(crit, {}) for m in metas]
        test_aucs = [s.get("test_auc", float("nan")) for s in sels]
        regrets = [s.get("regret", float("nan")) for s in sels]
        chosen = [s.get("selected_strategy") for s in sels]
        chosen_clean = [c for c in chosen if c]
        modal = (
            max(set(chosen_clean), key=chosen_clean.count)
            if chosen_clean else None
        )
        rows.append({
            "dataset_name": dataset_name,
            "selection_criterion": crit,
            "selected_strategy": modal,
            "selected_strategy_per_fold": ";".join(
                str(c) for c in chosen
            ),
            "mean_test_auc": (
                float(np.nanmean(test_aucs)) if test_aucs else float("nan")
            ),
            "mean_regret_vs_oracle": (
                float(np.nanmean(regrets)) if regrets else float("nan")
            ),
            "oracle_max_test_auc": oracle_mean,
            "n_rows": n_rows,
        })
    return rows


def select_best_columns(
    log_folder_parent_path_regex: str,
    n_workers: int,
    datasets_file: Optional[str] = None,
) -> None:
    matched = glob.glob(log_folder_parent_path_regex)
    if not matched:
        Logger.Warn(f"No log folders matched: {log_folder_parent_path_regex}")
        return

    # Any time we run with more than one worker we schedule datasets and folds
    # concurrently, so every individual classifier must stay single-threaded.
    global _FORCE_CLASSIFIER_SINGLE_THREAD
    _FORCE_CLASSIFIER_SINGLE_THREAD = n_workers > 1

    for log_folder_path in matched:
        if not os.path.isdir(log_folder_path):
            continue
        Logger.Log(f"\n=== Selecting best columns for: {log_folder_path} ===")

        try:
            _set_classifier_from_note(log_folder_path)
        except Exception as ex:
            Logger.Warn(f"Cannot determine classifier from note: {ex}; skipping")
            continue
        outer_agent_model_name = _get_outer_agent_from_note(log_folder_path)
        Logger.Log(f"Classifier: {Properties.classifier}, outer agent: {outer_agent_model_name}")

        pkl_files_with_folds = _collect_full_weight_pkl_files(log_folder_path)
        if not pkl_files_with_folds:
            Logger.Warn(f"No full_weight PKL files found under {log_folder_path}")
            continue

        groups = _group_file_paths_by_dataset_and_type(pkl_files_with_folds)
        dataset_to_files: Dict[str, List[str]] = {}
        for (dataset_name, type_val), file_paths in groups.items():
            if type_val != "full_weight":
                continue
            dataset_to_files[dataset_name] = file_paths

        if datasets_file:
            allowed_stems = load_dataset_stems_from_file(datasets_file)
            skipped = sorted(
                name
                for name in dataset_to_files
                if not dataset_name_matches_allowed_stem(name, allowed_stems)
            )
            dataset_to_files = {
                name: paths
                for name, paths in dataset_to_files.items()
                if dataset_name_matches_allowed_stem(name, allowed_stems)
            }
            Logger.Log(
                f"Filtered to {len(dataset_to_files)} datasets from "
                f"{datasets_file} (exact stem match); skipped {len(skipped)}"
            )
            if skipped:
                Logger.Log(f"Skipped datasets: {', '.join(skipped)}")
            missing = sorted(
                stem
                for stem in allowed_stems
                if not any(
                    dataset_name_matches_allowed_stem(name, {stem})
                    for name in dataset_to_files
                )
            )
            if missing:
                Logger.Warn(
                    f"No full_weight PKLs for allowed stems: {', '.join(missing)}"
                )

        strategy_names = list(STRATEGY_NAMES)
        strategy_rows: Dict[str, List[Dict]] = {n: [] for n in strategy_names}
        meta_rows: List[Dict] = []

        dataset_names = sorted(dataset_to_files.keys())

        # --- Phase 1: build each dataset's master frame + outer-fold splits.
        # PKL loading is mostly IO-bound, so prep across datasets in parallel.
        def _prep(name: str) -> Tuple[str, Optional[_DatasetContext]]:
            try:
                return name, _prepare_dataset(
                    name, dataset_to_files[name], n_workers
                )
            except Exception as ex:
                Logger.Error(f"Failed to prepare dataset '{name}'", ex=ex)
                import traceback

                traceback.print_exc()
                return name, None

        if n_workers > 1 and len(dataset_names) > 1:
            with ThreadPoolExecutor(
                max_workers=min(n_workers, len(dataset_names))
            ) as ex:
                prepared = list(ex.map(_prep, dataset_names))
        else:
            prepared = [_prep(name) for name in dataset_names]

        contexts: Dict[str, _DatasetContext] = {
            name: ctx for name, ctx in prepared if ctx is not None
        }

        # --- Phase 2: run every (dataset, fold) pair as an independent task on
        # a single shared pool. The worker budget is split between the
        # fold-level pool (``concurrent_folds`` tasks at once) and each fold's
        # inner per-file pool (``inner_workers``) so the product stays ~=
        # n_workers and we do not oversubscribe the CPU.
        fold_tasks: List[Tuple[str, int]] = [
            (name, fold_i)
            for name in dataset_names
            if name in contexts
            for fold_i in range(len(contexts[name].folds))
        ]
        # Most wall time per fold is per-file inner-CV OOF (dozens of PKL files ×
        # INNER_N_SPLITS fits). If we launch every (dataset, fold) at once,
        # inner_workers becomes 1 and those fits run strictly serial inside each
        # thread — e.g. 35 concurrent x 1 inner with 40 CPUs and 50 files/fold.
        # Cap concurrent folds so inner_workers stays >= MIN_INNER_WORKERS.
        min_inner_workers = max(1, min(8, n_workers // 5))
        concurrent_folds = max(
            1, min(len(fold_tasks), n_workers // min_inner_workers)
        )
        inner_workers = max(1, n_workers // concurrent_folds)
        Logger.Log(
            f"Scheduling {len(fold_tasks)} (dataset, fold) tasks: "
            f"{concurrent_folds} concurrent x {inner_workers} inner workers "
            f"(min_inner={min_inner_workers}, budget={n_workers})"
        )

        fold_results: Dict[str, Dict[int, Dict[str, Dict]]] = {
            name: {} for name in contexts
        }

        def _run_fold(task: Tuple[str, int]) -> Tuple[str, int, Dict[str, Dict]]:
            name, fold_i = task
            ctx = contexts[name]
            train_idx, test_idx = ctx.folds[fold_i]
            try:
                res = _process_one_fold(
                    ctx, fold_i, train_idx, test_idx, inner_workers
                )
            except Exception as ex:
                Logger.Error(
                    f"Failed fold {fold_i} of dataset '{name}'", ex=ex
                )
                import traceback

                traceback.print_exc()
                res = {}
            return name, fold_i, res

        if concurrent_folds > 1 and len(fold_tasks) > 1:
            with ThreadPoolExecutor(max_workers=concurrent_folds) as ex:
                for name, fold_i, res in ex.map(_run_fold, fold_tasks):
                    fold_results[name][fold_i] = res
        else:
            for task in fold_tasks:
                name, fold_i, res = _run_fold(task)
                fold_results[name][fold_i] = res

        # --- Aggregate per dataset (folds in order).
        for name in dataset_names:
            ctx = contexts.get(name)
            if ctx is None:
                continue
            ordered = [fold_results[name][i] for i in sorted(fold_results[name])]
            try:
                out = _aggregate_dataset(ctx, ordered)
            except Exception as ex:
                Logger.Error(f"Failed to aggregate dataset '{name}'", ex=ex)
                continue
            for sname in strategy_names:
                if sname in out:
                    strategy_rows[sname].append(out[sname])
            meta_rows.extend(out.get("__meta_rows__", []))

        strategy_dfs: Dict[str, pd.DataFrame] = {
            name: pd.DataFrame(strategy_rows[name]) for name in strategy_names
        }
        meta_df = pd.DataFrame(meta_rows)

        comparison_df = _build_comparison_df(strategy_dfs, meta_df, log_folder_path)

        output_path = os.path.join(
            log_folder_path,
            f"selected_columns_{Properties.classifier}_{outer_agent_model_name}.xlsx",
        )
        _write_xlsx(output_path, strategy_dfs, comparison_df, meta_df)
        Logger.Log(f"Saved selected-columns report to: {output_path}")



def _has_results(df: pd.DataFrame) -> bool:
    return not df.empty and df["mean_test_auc"].notna().any()


_COMPARISON_COL_BY_STRATEGY: Dict[str, str] = {
    # Strategies 1, 2 and 3.5 are disabled (see STRATEGY_NAMES).
    # "Strategy1_BestFile": "strategy1_best_file_test_auc",
    # "Strategy2_FeatureSelection": "strategy2_feature_selection_test_auc",
    "Strategy3_TopKEnsemble": "strategy3_topk_ensemble_test_auc",
    # "Strategy3_5_CaruanaEnsemble": "strategy3_5_caruana_test_auc",
    "Strategy4_LRStacking": "strategy4_lr_stacking_test_auc",
    "Strategy5_NNLSWeightedEnsemble": "strategy5_nnls_test_auc",
    # Combining strategies (ensembles of strategies).
    "MeanOfStrategies": "mean_of_strategies_test_auc",
    "SuperLearner_NNLS": "superlearner_nnls_test_auc",
    "SuperLearner_LR": "superlearner_lr_test_auc",
    "Blend_S4_S5": "blend_s4_s5_test_auc",
}


def _build_comparison_df(
    strategy_dfs: Dict[str, pd.DataFrame],
    meta_df: pd.DataFrame,
    log_folder_path: str,
) -> pd.DataFrame:
    if not any(_has_results(df) for df in strategy_dfs.values()):
        return pd.DataFrame()

    # Try to pull the old "max" full_weight AUC from a prior combined report
    # so the user can see it side-by-side with the new train/test methodology.
    old_max_by_dataset: Dict[str, float] = {}
    for candidate in sorted(
        glob.glob(os.path.join(log_folder_path, "auc_analysis_*_combined.xlsx"))
    ):
        try:
            xls = pd.ExcelFile(candidate)
            if "DatasetCombinedAuc" in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name="DatasetCombinedAuc")
                if "dataset_name" in df.columns and "auc_full_weight" in df.columns:
                    for _, row in df.iterrows():
                        old_max_by_dataset[row["dataset_name"]] = row[
                            "auc_full_weight"
                        ]
        except Exception:
            continue

    # Lookups from the meta-selection table: oracle per dataset and each
    # selection criterion's selected test AUC + regret per dataset.
    oracle_by_dataset: Dict[str, float] = {}
    crit_auc: Dict[Tuple[str, str], float] = {}
    crit_regret: Dict[Tuple[str, str], float] = {}
    if meta_df is not None and not meta_df.empty:
        for _, mr in meta_df.iterrows():
            ds = mr["dataset_name"]
            crit = mr["selection_criterion"]
            oracle_by_dataset[ds] = mr.get("oracle_max_test_auc", float("nan"))
            crit_auc[(ds, crit)] = mr.get("mean_test_auc", float("nan"))
            crit_regret[(ds, crit)] = mr.get(
                "mean_regret_vs_oracle", float("nan")
            )

    base_df = next(
        (df for df in strategy_dfs.values() if _has_results(df)),
        pd.DataFrame(),
    )
    rows: List[Dict] = []
    for _, r in base_df.iterrows():
        dataset_name = r["dataset_name"]
        initial = r.get("initial_auc")
        row = {
            "dataset_name": dataset_name,
            "baseline_auc_original_only": initial,
            "old_combined_full_weight_auc": old_max_by_dataset.get(
                dataset_name, float("nan")
            ),
            "oracle_max_test_auc": oracle_by_dataset.get(
                dataset_name, float("nan")
            ),
        }
        for strat_name, col_name in _COMPARISON_COL_BY_STRATEGY.items():
            df = strategy_dfs.get(strat_name, pd.DataFrame())
            match = df[df["dataset_name"] == dataset_name] if not df.empty else df
            auc = (
                float(match["mean_test_auc"].iloc[0])
                if not match.empty
                else float("nan")
            )
            row[col_name] = auc
            row[col_name.replace("_test_auc", "_vs_baseline_rre_pct")] = (
                (auc - initial) / initial * 100
                if initial and not np.isnan(initial) and initial != 0
                else float("nan")
            )
        # Per-criterion selected test AUC + regret vs oracle.
        for crit in SELECTION_CRITERIA:
            row[f"sel_{crit}_test_auc"] = crit_auc.get(
                (dataset_name, crit), float("nan")
            )
            row[f"sel_{crit}_regret"] = crit_regret.get(
                (dataset_name, crit), float("nan")
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].round(4)
    return df


def _write_xlsx(
    output_path: str,
    strategy_dfs: Dict[str, pd.DataFrame],
    comparison_df: pd.DataFrame,
    meta_df: Optional[pd.DataFrame] = None,
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    for df in strategy_dfs.values():
        if not df.empty:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].round(4)
    if meta_df is not None and not meta_df.empty:
        numeric_cols = meta_df.select_dtypes(include=[np.number]).columns
        meta_df[numeric_cols] = meta_df[numeric_cols].round(4)
    writer_kwargs = {"engine": "openpyxl"}
    if os.path.isfile(output_path):
        writer_kwargs["mode"] = "a"
        writer_kwargs["if_sheet_exists"] = "replace"
    with pd.ExcelWriter(output_path, **writer_kwargs) as writer:
        for name, df in strategy_dfs.items():
            if _has_results(df):
                # Excel sheet names must be <= 31 chars.
                df.to_excel(writer, sheet_name=name[:31], index=False)
        if meta_df is not None and not meta_df.empty:
            meta_df.to_excel(writer, sheet_name="MetaSelection", index=False)
        if not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="Comparison", index=False)


if __name__ == "__main__":
    assert_gil_disabled()
    print(f"CWD: {os.getcwd()}")
    log_folder_parent_path_regex = get_value_from_argument(
        "--log_folder_parent_path_regex", True
    )
    num_workers = get_value_from_argument("--num_workers", False)
    if num_workers is None:
        num_workers = max(1, get_real_cpu_count() or 4)
    else: 
        num_workers = max(1, int(num_workers))
    # if log_folder_parent_path_regex is None:
    #     log_folder_parent_path_regex = "scripts/inferences/log_20260318_7z5w2yn8"
    
    datasets_file = get_value_from_argument(
        "--datasets_file",
        False,
        "Path to file with dataset paths (one per line); only exact stem matches are processed",
    )
    Logger.Log(
        f"Log folder parent path regex: {log_folder_parent_path_regex}, "
        f"num_workers: {num_workers}, datasets_file: {datasets_file or '(all)'}"
    )

    select_best_columns(log_folder_parent_path_regex, num_workers, datasets_file)
