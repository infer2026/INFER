import os
import re
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, NamedTuple, Tuple, Optional
from sklearn.model_selection import StratifiedKFold

from Data.Dataset import Dataset
from Operators.Operator import Operator, outputType
from Evaluation.Classifiers.Classifier import ClassifierFactory
from RL.AgentUtils import get_real_cpu_count
from RL.scripts.AggregateAucByDatasetType import add_aggregated_sheet_with_correlation
from Utils.Logger import Logger
from RL.DatasetUtils import get_datasets_from_file


CombinedAucResult = NamedTuple(
    "CombinedAucResult",
    [
        ("auc", float),
        ("accuracy", float),
        ("f1", float),
        ("num_folds", int),
        ("total_rows", int),
        ("initial_auc", float),
        ("initial_accuracy", float),
        ("initial_f1", float),
    ],
)

MetricsResult = NamedTuple(
    "MetricsResult", [("auc", float), ("accuracy", float), ("f1", float)]
)


def _infer_type_from_path(file_path: str) -> str:
    """Infer type (full_weight/random_walk/unknown) from file path. No PKL load."""
    if "full_weight" in file_path:
        return "full_weight"
    if "random_walk" in file_path:
        return "random_walk"
    return "unknown"


def _group_file_paths_by_dataset_and_type(
    pkl_files_with_folds: List[Tuple[str, str]],
) -> Dict[Tuple[str, str], List[str]]:
    """
    Group file paths by (dataset_name, type) using only filename and path (no PKL load).
    Returns dict mapping (dataset_name, type) -> list of file_paths.
    """
    groups: Dict[Tuple[str, str], List[str]] = {}
    for file_path, _ in pkl_files_with_folds:
        dataset_name = _extract_dataset_name_from_filename(os.path.basename(file_path))
        type_val = _infer_type_from_path(file_path)
        key = (dataset_name, type_val)
        groups.setdefault(key, []).append(file_path)
    return groups


def load_dataset_stems_from_file(filepath: str) -> set[str]:
    """Read dataset path lines; return filename stems (exact names, no substring matching)."""
    from pathlib import Path

    stems: set[str] = set()
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                stems.add(Path(line).stem)
    return stems


def dataset_name_matches_allowed_stem(
    dataset_name: str, allowed_stems: set[str]
) -> bool:
    """True if ``dataset_name`` equals a stem from the file (case-insensitive)."""
    allowed_cf = {s.casefold() for s in allowed_stems}
    return dataset_name.casefold() in allowed_cf


def _extract_dataset_name_from_filename(filename: str) -> str:
    """
    Extract dataset name from pkl filename.
    Expected format: gen_datasetname_0.pkl -> datasetname
    """
    # Remove extension
    basename = os.path.splitext(filename)[0]
    # Pattern: gen_<dataset_name>_<number>
    match = re.match(r"gen_(.+)_\d+", basename)
    if match:
        return match.group(1)
    # Fallback: return the basename without gen_ prefix if exists
    if basename.startswith("gen_"):
        return basename[4:]
    return basename


def _classify_column_types(
    df: pd.DataFrame, column_names: List[str]
) -> Tuple[int, int]:
    """
    Classify columns as numeric or discrete using Operator.getSeriesType.
    Returns: (num_numeric, num_discrete)
    """
    num_numeric = 0
    num_discrete = 0

    cols_type = Operator.get_dataframe_list_types(df[column_names])
    for col_type in cols_type:
        if col_type == outputType.Numeric:
            num_numeric += 1
        elif col_type == outputType.Discrete:
            num_discrete += 1

    return num_numeric, num_discrete


def _get_original_datasets_from_kfold(
    base_folder: str = "scripts/kfolds/82_datasets/",
) -> dict[str, Dataset]:
    fold_files = ["fold_1_train.txt", "fold_1_test.txt"]
    fold_files = [os.path.join(base_folder, f) for f in fold_files]

    datasets = []
    for fold_file in fold_files:
        datasets.extend(get_datasets_from_file(fold_file))

    datasets = {d.name: d for d in datasets}
    return datasets


def _calculate_metrics_for_columns(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    classifier_n_jobs: Optional[int] = None,
) -> MetricsResult:
    """
    Calculate AUC, accuracy, and F1 for a given set of feature columns using 5-fold cross validation.
    Uses the classifier specified in Properties.classifier.
    Returns a MetricsResult with mean AUC, accuracy, and F1 across all folds.
    When classifier_n_jobs is set (e.g. 1 under a thread pool), the classifier uses that many threads.
    """
    # Select only the feature columns and target
    selected_columns = feature_columns + [target_column]
    df_subset = df[selected_columns].copy()

    # Create 5-fold cross validation (stratified)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    auc_scores = []
    accuracy_scores = []
    f1_scores = []
    for fold_idx, (train_indices, test_indices) in enumerate(
        skf.split(df_subset, df_subset[target_column])
    ):
        train_df = df_subset.iloc[train_indices].copy()
        test_df = df_subset.iloc[test_indices].copy()

        # Build and evaluate classifier
        try:
            classifier = ClassifierFactory.create(n_jobs=classifier_n_jobs)
            classifier.buildClassifier(train_df)
            evaluation_info = classifier.evaluateClassifier(test_df)
            auc = evaluation_info.get_roc_auc_score()
            accuracy = evaluation_info.get_accuracy_score()
            f1 = evaluation_info.get_f1_score()
            auc_scores.append(auc)
            accuracy_scores.append(accuracy)
            f1_scores.append(f1)
        except Exception as e:
            Logger.Error(f"Error calculating metrics in fold {fold_idx}", ex=e)
            # Skip this fold if there's an error
            continue

    if not auc_scores:
        return MetricsResult(auc=float("nan"), accuracy=float("nan"), f1=float("nan"))

    return MetricsResult(
        auc=np.mean(auc_scores),
        accuracy=np.mean(accuracy_scores),
        f1=np.mean(f1_scores),
    )


def _calculate_combined_dataset_auc(
    file_paths: List[str],
    original_dataset: Optional[Dataset] = None,
    num_generated: int = 5,
    dataset_name: Optional[str] = None,
    initial_metrics: Optional[MetricsResult] = None,
    classifier_n_jobs: Optional[int] = None,
    *,
    target_series: Optional[pd.Series] = None,
    target_column_name: Optional[str] = None,
) -> CombinedAucResult:
    """
    Load all PKL files for a dataset, combine rows using columns that appear in every frame
    (original + generated keep their original names). Compute AUC, accuracy, and F1.
    When initial_metrics is provided, reuse it instead of recomputing (avoids duplicate work per dataset).
    When target_series and target_column_name are provided (worker path), original_dataset is not used.
    """
    if not file_paths:
        return CombinedAucResult(
            auc=float("nan"),
            accuracy=float("nan"),
            f1=float("nan"),
            num_folds=0,
            total_rows=0,
            initial_auc=float("nan"),
            initial_accuracy=float("nan"),
            initial_f1=float("nan"),
        )
    try:
        frames = [pd.read_pickle(path) for path in file_paths]
        if not frames:
            return CombinedAucResult(
                auc=float("nan"),
                accuracy=float("nan"),
                f1=float("nan"),
                num_folds=len(file_paths),
                total_rows=0,
                initial_auc=float("nan"),
                initial_accuracy=float("nan"),
                initial_f1=float("nan"),
            )

        # Resolve target column: from Dataset or from worker args (avoids pickling Dataset in workers)
        if target_series is not None and target_column_name is not None:
            target_column = target_series
        elif original_dataset is not None:
            target_column = original_dataset.getTargetClassColumn()
            target_column_name = target_column.name
        else:
            return CombinedAucResult(
                auc=float("nan"),
                accuracy=float("nan"),
                f1=float("nan"),
                num_folds=len(file_paths),
                total_rows=0,
                initial_auc=float("nan"),
                initial_accuracy=float("nan"),
                initial_f1=float("nan"),
            )

        all_cols = []
        all_cols_names = set()
        for frame in frames:
            for c in frame.columns:
                if (c not in all_cols_names) and (c != target_column_name):
                    all_cols_names.add(c)
                    all_cols.append(frame[c])
        combined_df = pd.concat(all_cols + [target_column], axis=1).reset_index(
            drop=True
        )
        feature_cols = [c for c in combined_df.columns if c != target_column_name]

        # Use provided initial_metrics or compute once (requires original_dataset)
        if initial_metrics is None and original_dataset is not None:
            initial_metrics = _calculate_metrics_for_columns(
                original_dataset.df,
                original_dataset.getAllColumnsName(False),
                target_column_name,
                classifier_n_jobs=classifier_n_jobs,
            )
        if initial_metrics is None:
            initial_metrics = MetricsResult(
                auc=float("nan"), accuracy=float("nan"), f1=float("nan")
            )
        metrics = _calculate_metrics_for_columns(
            combined_df,
            feature_cols,
            target_column_name,
            classifier_n_jobs=classifier_n_jobs,
        )
        return CombinedAucResult(
            auc=metrics.auc,
            accuracy=metrics.accuracy,
            f1=metrics.f1,
            num_folds=len(file_paths),
            total_rows=len(combined_df),
            initial_auc=initial_metrics.auc,
            initial_accuracy=initial_metrics.accuracy,
            initial_f1=initial_metrics.f1,
        )
    except Exception as e:
        Logger.Error("Error calculating combined dataset AUC", ex=e)
        return CombinedAucResult(
            auc=float("nan"),
            accuracy=float("nan"),
            f1=float("nan"),
            num_folds=len(file_paths),
            total_rows=0,
            initial_auc=float("nan"),
            initial_accuracy=float("nan"),
            initial_f1=float("nan"),
        )


def aggregate_auc_data(df):
    """
    Aggregate AUC data by dataset_name and type.

    Args:
        df: DataFrame containing the original data
        auc_columns: List of column names containing AUC scores

    Returns:
        DataFrame with aggregated results
    """
    aggregated_rows = []
    auc_columns = [
        col for col in df.columns if "auc" in col.lower() and "gen" in col.lower()
    ]
    accuracy_columns = [
        col for col in df.columns if "accuracy" in col.lower() and "gen" in col.lower()
    ]
    f1_columns = [
        col for col in df.columns if "f1" in col.lower() and "gen" in col.lower()
    ]

    for dataset_name in sorted(df["dataset_name"].unique()):
        dataset_df = df[df["dataset_name"] == dataset_name]

        row_data = {"dataset_name": dataset_name}

        # Add number of original columns (should be same for all rows with same dataset_name)
        if "num_original_columns" in df.columns:
            num_original_cols = (
                dataset_df["num_original_columns"].iloc[0]
                if len(dataset_df) > 0
                else None
            )
            row_data["num_original_columns"] = num_original_cols

        # Add initial AUC (should be same for all rows with same dataset_name)
        if "initial_auc" in df.columns:
            initial_auc_val = (
                dataset_df["initial_auc"].iloc[0] if len(dataset_df) > 0 else None
            )
            row_data["initial_auc"] = initial_auc_val

        # Add initial accuracy and F1 if available
        if "initial_accuracy" in df.columns:
            initial_accuracy_val = (
                dataset_df["initial_accuracy"].iloc[0] if len(dataset_df) > 0 else None
            )
            row_data["initial_accuracy"] = initial_accuracy_val

        if "initial_f1" in df.columns:
            initial_f1_val = (
                dataset_df["initial_f1"].iloc[0] if len(dataset_df) > 0 else None
            )
            row_data["initial_f1"] = initial_f1_val

        for type_val in ["full_weight", "random_walk"]:
            type_df = dataset_df[dataset_df["type"] == type_val]

            if len(type_df) > 0:
                # Get all AUC values from all AUC columns for this type
                all_auc_values = type_df[auc_columns].values.flatten()
                # Remove any NaN values
                all_auc_values = all_auc_values[~pd.isna(all_auc_values)]

                if len(all_auc_values) > 0:
                    row_data[f"{type_val}_max_auc"] = all_auc_values.max()
                    row_data[f"{type_val}_mean_auc"] = all_auc_values.mean()
                else:
                    row_data[f"{type_val}_max_auc"] = None
                    row_data[f"{type_val}_mean_auc"] = None

                # Get all accuracy values for this type
                if accuracy_columns:
                    all_accuracy_values = type_df[accuracy_columns].values.flatten()
                    all_accuracy_values = all_accuracy_values[
                        ~pd.isna(all_accuracy_values)
                    ]

                    if len(all_accuracy_values) > 0:
                        row_data[f"{type_val}_max_accuracy"] = all_accuracy_values.max()
                        row_data[f"{type_val}_mean_accuracy"] = (
                            all_accuracy_values.mean()
                        )
                    else:
                        row_data[f"{type_val}_max_accuracy"] = None
                        row_data[f"{type_val}_mean_accuracy"] = None

                # Get all F1 values for this type
                if f1_columns:
                    all_f1_values = type_df[f1_columns].values.flatten()
                    all_f1_values = all_f1_values[~pd.isna(all_f1_values)]

                    if len(all_f1_values) > 0:
                        row_data[f"{type_val}_max_f1"] = all_f1_values.max()
                        row_data[f"{type_val}_mean_f1"] = all_f1_values.mean()
                    else:
                        row_data[f"{type_val}_max_f1"] = None
                        row_data[f"{type_val}_mean_f1"] = None
            else:
                row_data[f"{type_val}_max_auc"] = None
                row_data[f"{type_val}_mean_auc"] = None
                row_data[f"{type_val}_max_accuracy"] = None
                row_data[f"{type_val}_mean_accuracy"] = None
                row_data[f"{type_val}_max_f1"] = None
                row_data[f"{type_val}_mean_f1"] = None

        # Calculate win indicators: 1 if full_weight > random_walk, else 0
        full_max = row_data.get("full_weight_max_auc")
        rand_max = row_data.get("random_walk_max_auc")
        if full_max is not None and rand_max is not None:
            row_data["win_by_max"] = 1 if full_max > rand_max else 0
        else:
            row_data["win_by_max"] = 0

        full_mean = row_data.get("full_weight_mean_auc")
        rand_mean = row_data.get("random_walk_mean_auc")
        if full_mean is not None and rand_mean is not None:
            row_data["win_by_mean"] = 1 if full_mean > rand_mean else 0
        else:
            row_data["win_by_mean"] = 0

        initial_auc = row_data.get("initial_auc")

        def _rre(val, base):
            if base is None or base == 0 or val is None:
                return None
            return ((val - base) / base) * 100

        row_data["full_weight_max_auc_rre"] = _rre(full_max, initial_auc)
        row_data["full_weight_mean_auc_rre"] = _rre(full_mean, initial_auc)
        row_data["random_walk_max_auc_rre"] = _rre(rand_max, initial_auc)
        row_data["random_walk_mean_auc_rre"] = _rre(rand_mean, initial_auc)

        aggregated_rows.append(row_data)

    # Create aggregated DataFrame
    aggregated_df = pd.DataFrame(aggregated_rows)

    # Calculate averages for RRE columns before removing them
    rre_columns = [
        "full_weight_max_auc_rre",
        "full_weight_mean_auc_rre",
        "random_walk_max_auc_rre",
        "random_walk_mean_auc_rre",
    ]
    rre_averages = {
        col.replace("_rre", "_rre_avg"): pd.to_numeric(
            aggregated_df[col], errors="coerce"
        ).mean()
        for col in rre_columns
    }

    # Build column order dynamically based on available columns
    column_order = [
        "dataset_name",
        "num_original_columns",
        "initial_auc",
        "full_weight_max_auc",
        "full_weight_mean_auc",
        "random_walk_max_auc",
        "random_walk_mean_auc",
        "win_by_max",
        "win_by_mean",
    ]

    # Add accuracy columns if available
    if "initial_accuracy" in aggregated_df.columns:
        column_order.insert(column_order.index("initial_auc") + 1, "initial_accuracy")
        column_order.extend(
            [
                "full_weight_max_accuracy",
                "full_weight_mean_accuracy",
                "random_walk_max_accuracy",
                "random_walk_mean_accuracy",
            ]
        )

    # Add F1 columns if available
    if "initial_f1" in aggregated_df.columns:
        column_order.extend(
            [
                "initial_f1",
                "full_weight_max_f1",
                "full_weight_mean_f1",
                "random_walk_max_f1",
                "random_walk_mean_f1",
            ]
        )

    # Filter to only columns that exist
    column_order = [col for col in column_order if col in aggregated_df.columns]
    aggregated_df = aggregated_df[column_order]

    # Add RRE average columns and store averages in first row
    for rre_avg_col, avg_value in rre_averages.items():
        aggregated_df[rre_avg_col] = None
        aggregated_df.at[0, rre_avg_col] = avg_value

    # Reorder to include RRE averages at the end
    aggregated_df = aggregated_df[column_order + list(rre_averages.keys())]

    # Round to 4 decimal places
    # aggregated_df = aggregated_df.round(4)

    return aggregated_df


def _analyze_single_pkl_file(
    file_path: str,
    fold_name: str,
    classifier_n_jobs: Optional[int] = None,
    initial_metrics_by_dataset: Optional[Dict[str, MetricsResult]] = None,
) -> Optional[dict]:
    """
    Analyze a single pkl file and calculate incremental AUC scores.
    When initial_metrics_by_dataset is provided, initial AUC is taken from it for the file's
    dataset instead of recomputing (PKL files share the same
    original dataset, so initial metrics are the same per dataset).
    """
    Logger.Debug(f"Analyzing: {os.path.basename(file_path)} (from {fold_name})")

    # Load the dataframe
    df = pd.read_pickle(file_path)

    # Extract dataset name
    dataset_name = _extract_dataset_name_from_filename(os.path.basename(file_path))

    # Infer type from file path
    if "full_weight" in file_path:
        file_type = "full_weight"
    elif "random_walk" in file_path:
        file_type = "random_walk"
    else:
        file_type = "unknown"

    # Identify columns
    all_columns = list(df.columns)
    target_column = all_columns[-1]  # Last column is target

    # Generated columns: last 5 columns before target
    num_generated = 5
    if len(all_columns) < num_generated + 1:
        Logger.Warn(
            f"Not enough columns in {file_path}. Expected at least {num_generated + 1} columns."
        )
        return None

    generated_columns = all_columns[
        -(num_generated + 1) : -1
    ]  # 5 columns before target
    original_columns = all_columns[
        : -(num_generated + 1)
    ]  # All columns except generated and target

    # Count original columns by type
    num_numeric, num_discrete = _classify_column_types(df, original_columns)

    # Calculate AUC incrementally
    results = {
        "dataset_name": dataset_name,
        "type": file_type,
        "fold_name": fold_name,
        "pkl_file": os.path.basename(file_path),
        "num_rows": len(df),
        "num_original_columns": len(original_columns),
        "num_numeric_original_columns": num_numeric,
        "num_discrete_original_columns": num_discrete,
    }

    # Use precomputed initial metrics for this dataset if available (PKL files derive from same original)
    metrics_dict = initial_metrics_by_dataset
    if metrics_dict is not None and dataset_name in metrics_dict:
        initial_metrics = metrics_dict[dataset_name]
        Logger.Debug(
            f"Initial AUC: {initial_metrics.auc:.4f}, Accuracy: {initial_metrics.accuracy:.4f}, F1: {initial_metrics.f1:.4f} (from precomputed)"
        )
    else:
        Logger.Debug("Calculating initial metrics (original columns only)...")
        initial_metrics = _calculate_metrics_for_columns(
            df, original_columns, target_column, classifier_n_jobs=classifier_n_jobs
        )
        Logger.Debug(
            f"Initial AUC: {initial_metrics.auc:.4f}, Accuracy: {initial_metrics.accuracy:.4f}, F1: {initial_metrics.f1:.4f}"
        )
    results["initial_auc"] = initial_metrics.auc
    results["initial_accuracy"] = initial_metrics.accuracy
    results["initial_f1"] = initial_metrics.f1

    # Calculate AUC after adding each generated column incrementally
    for i in range(1, num_generated + 1):
        feature_columns = original_columns + generated_columns[:i]
        metrics = _calculate_metrics_for_columns(
            df, feature_columns, target_column, classifier_n_jobs=classifier_n_jobs
        )
        results[f"auc_after_gen_{i}"] = metrics.auc
        results[f"accuracy_after_gen_{i}"] = metrics.accuracy
        results[f"f1_after_gen_{i}"] = metrics.f1

    return results


def _initial_metrics_for_dataset_name(
    original_datasets: dict[str, Dataset], dataset_name: str
) -> Tuple[str, MetricsResult]:
    """One dataset’s initial metrics; classifier_n_jobs=1 so outer thread pool does not oversubscribe."""
    orig = original_datasets[dataset_name]
    target_col = orig.getTargetClassColumn().name
    metrics = _calculate_metrics_for_columns(
        orig.df,
        orig.getAllColumnsName(False),
        target_col,
        classifier_n_jobs=1,
    )
    return (dataset_name, metrics)


def _compute_initial_metrics_by_dataset(
    original_datasets: dict[str, Dataset],
    dataset_names: List[str],
) -> Dict[str, MetricsResult]:
    """Compute initial (original-columns-only) metrics once per dataset. Reused by combined and per-file analysis."""
    names = [dn for dn in dataset_names if dn in original_datasets]
    result: Dict[str, MetricsResult] = {}
    if not names:
        return result
    n_workers = min(len(names), get_real_cpu_count() or 4)
    if n_workers <= 1:
        for dataset_name in names:
            dn, m = _initial_metrics_for_dataset_name(original_datasets, dataset_name)
            result[dn] = m
        return result
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for dn, m in ex.map(
            lambda d: _initial_metrics_for_dataset_name(original_datasets, d), names
        ):
            result[dn] = m
    return result


def _handle_combined_dataset_analysis(
    pkl_files_with_folds: List[Tuple[str, str]],
    original_datasets: dict[str, Dataset],
    n_workers: Optional[int] = None,
    initial_metrics_by_dataset: Optional[Dict[str, MetricsResult]] = None,
) -> pd.DataFrame:
    """
    Handle all files of the same dataset and type together.
    Combines rows from multiple PKL files for each dataset and computes AUC, accuracy, and F1.
    When initial_metrics_by_dataset is provided (from analyze_all_pkl_files), reuse it; else compute once per dataset.
    """
    Logger.Log("\n=== Handling combined dataset analysis (same dataset and type) ===")

    # Group file paths by dataset and type
    groups = _group_file_paths_by_dataset_and_type(pkl_files_with_folds)

    # Datasets we will process (have original and type in full_weight/random_walk)
    dataset_type_paths: List[Tuple[str, str, List[str]]] = []
    for (dataset_name, type_val), file_paths in groups.items():
        if type_val not in ("full_weight", "random_walk"):
            continue
        if dataset_name not in original_datasets:
            Logger.Warn(
                f"No original dataset found for '{dataset_name}', skipping combined analysis"
            )
            continue
        dataset_type_paths.append((dataset_name, type_val, file_paths))

    if not dataset_type_paths:
        return pd.DataFrame()

    unique_datasets = list({dn for dn, _, _ in dataset_type_paths})
    if initial_metrics_by_dataset is None:
        initial_metrics_by_dataset = _compute_initial_metrics_by_dataset(
            original_datasets, unique_datasets
        )
    else:
        missing = [dn for dn in unique_datasets if dn not in initial_metrics_by_dataset]
        if missing:
            n_workers = min(len(missing), get_real_cpu_count() or 4)
            if n_workers <= 1:
                for dataset_name in missing:
                    _, m = _initial_metrics_for_dataset_name(
                        original_datasets, dataset_name
                    )
                    initial_metrics_by_dataset[dataset_name] = m
            else:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    for dn, m in ex.map(
                        lambda d: _initial_metrics_for_dataset_name(
                            original_datasets, d
                        ),
                        missing,
                    ):
                        initial_metrics_by_dataset[dn] = m

    # Combined analysis always runs sequentially (pickling large target_series / simpler I/O). Per-file uses threads.
    tasks_with_dataset = [
        (
            dataset_name,
            type_val,
            file_paths,
            original_datasets[dataset_name],
            initial_metrics_by_dataset[dataset_name],
        )
        for dataset_name, type_val, file_paths in dataset_type_paths
    ]
    by_dataset: Dict[str, Dict] = {}
    n_tasks = len(tasks_with_dataset)
    for i, (
        dataset_name,
        type_val,
        file_paths,
        original_dataset,
        initial_metrics,
    ) in enumerate(tasks_with_dataset):
        if n_tasks > 1 and ((i + 1) % 10 == 0 or (i + 1) == n_tasks):
            Logger.Log(
                f"  Combined analysis: {i + 1}/{n_tasks} ({dataset_name} {type_val})"
            )
        result = _calculate_combined_dataset_auc(
            file_paths,
            original_dataset=original_dataset,
            dataset_name=dataset_name,
            initial_metrics=initial_metrics,
            classifier_n_jobs=None,
        )
        if dataset_name not in by_dataset:
            by_dataset[dataset_name] = {"dataset_name": dataset_name}
        row = by_dataset[dataset_name]
        row[f"auc_{type_val}"] = result.auc
        row[f"accuracy_{type_val}"] = result.accuracy
        row[f"f1_{type_val}"] = result.f1
        row[f"num_folds_{type_val}"] = result.num_folds
        row[f"total_rows_{type_val}"] = result.total_rows
        row["initial_auc"] = result.initial_auc
        row["initial_accuracy"] = result.initial_accuracy
        row["initial_f1"] = result.initial_f1

    # Build combined DataFrame
    combined_rows = []
    for dataset_name in sorted(by_dataset.keys()):
        row = by_dataset[dataset_name].copy()
        initial_auc = row.get("initial_auc")

        # Calculate RRE for AUC only
        if initial_auc is not None and not np.isnan(initial_auc) and initial_auc != 0:
            for type_val in ("full_weight", "random_walk"):
                auc_val = row.get(f"auc_{type_val}")
                if auc_val is not None and not np.isnan(auc_val):
                    row[f"rre_{type_val}"] = (
                        (auc_val - initial_auc) / initial_auc
                    ) * 100
                else:
                    row[f"rre_{type_val}"] = np.nan
        else:
            row["rre_full_weight"] = np.nan
            row["rre_random_walk"] = np.nan

        combined_rows.append(row)

    combined_df = pd.DataFrame(combined_rows)

    if len(combined_df) > 0:
        numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
        combined_df[numeric_cols] = combined_df[numeric_cols].round(4)

        # Add mean and max RRE columns for AUC only (value in first row, like aggregate_auc_data)
        for suffix in ("full_weight", "random_walk"):
            rre_col = f"rre_{suffix}"
            if rre_col in combined_df.columns:
                rre_vals = pd.to_numeric(combined_df[rre_col], errors="coerce")
                combined_df[f"rre_{suffix}_mean"] = np.nan
                combined_df[f"rre_{suffix}_max"] = np.nan
                combined_df.at[0, f"rre_{suffix}_mean"] = rre_vals.mean()
                combined_df.at[0, f"rre_{suffix}_max"] = rre_vals.max()

        # Reorder columns: dataset_name, initial_*, auc_*, accuracy_*, f1_*, rre_*, num_folds_*, total_rows_*, rre_*_mean, rre_*_max
        col_order = [
            "dataset_name",
            "initial_auc",
            "initial_accuracy",
            "initial_f1",
            "auc_full_weight",
            "auc_random_walk",
            "accuracy_full_weight",
            "accuracy_random_walk",
            "f1_full_weight",
            "f1_random_walk",
            "rre_full_weight",
            "rre_random_walk",
            "num_folds_full_weight",
            "num_folds_random_walk",
            "total_rows_full_weight",
            "total_rows_random_walk",
            "rre_full_weight_mean",
            "rre_full_weight_max",
            "rre_random_walk_mean",
            "rre_random_walk_max",
        ]
        combined_df = combined_df[[c for c in col_order if c in combined_df.columns]]

    Logger.Log(
        f"  Combined dataset analysis complete: {len(combined_df)} datasets processed"
    )
    return combined_df


def _handle_per_file_analysis(
    pkl_files_with_folds: List[Tuple[str, str]],
    n_workers: Optional[int] = None,
    initial_metrics_by_dataset: Optional[Dict[str, MetricsResult]] = None,
) -> pd.DataFrame:
    """
    Handle per-file analysis. Analyze each PKL file in parallel with ThreadPoolExecutor when
    n_workers > 1. classifier_n_jobs=1 per task in the threaded path to avoid oversubscription.
    When initial_metrics_by_dataset is provided, initial AUC is not recomputed per file (reused per dataset).
    """
    Logger.Log("\n=== Handling per-file analysis ===")

    args_list = [
        (file_path, fold_name) for file_path, fold_name in pkl_files_with_folds
    ]
    if n_workers is None:
        n_workers = max(1, get_real_cpu_count() or 4)
    n_workers = min(n_workers, len(args_list))

    def _one(task: Tuple[str, str]) -> Optional[dict]:
        file_path, fold_name = task
        try:
            inner_n_jobs: Optional[int] = 1 if n_workers > 1 else None
            return _analyze_single_pkl_file(
                file_path,
                fold_name,
                classifier_n_jobs=inner_n_jobs,
                initial_metrics_by_dataset=initial_metrics_by_dataset,
            )
        except Exception as e:
            Logger.Error(f"Error processing {file_path}", ex=e)
            import traceback

            traceback.print_exc()
            return None

    all_results: List[dict] = []

    if n_workers <= 1 or len(args_list) <= 1:
        for i, task in enumerate(args_list):
            result = _one(task)
            if result is not None:
                all_results.append(result)
            if (i + 1) % 10 == 0 or (i + 1) == len(args_list):
                Logger.Log(f"  Completed {i + 1}/{len(args_list)} files")
    else:
        Logger.Log(f"  Using {n_workers} worker threads (per-file)")
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            for i, result in enumerate(executor.map(_one, args_list)):
                if result is not None:
                    all_results.append(result)
                if (i + 1) % 10 == 0 or (i + 1) == len(args_list):
                    Logger.Log(f"  Completed {i + 1}/{len(args_list)} files")

    if len(all_results) == 0:
        Logger.Warn("No results collected")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_results)
    numeric_columns = results_df.select_dtypes(include=[np.number]).columns
    results_df[numeric_columns] = results_df[numeric_columns].round(4)

    Logger.Log(f"  Per-file analysis complete: {len(results_df)} files processed")
    return results_df


def analyze_all_pkl_files(
    pkl_files_with_folds: List[Tuple[str, str]],
    output_csv_path: str = None,
    skip_per_file_analysis: bool = False,
) -> pd.DataFrame:
    """
    Analyze pkl files and calculate AUC, F1, and accuracy.

    Args:
        pkl_files_with_folds: list of tuples (file_path, fold_name)
        output_csv_path: path to save the CSV output (optional)
        skip_per_file_analysis: if True, skip per-file analysis and only
            compute combined-dataset AUC from file paths.

    Returns:
        DataFrame with per-file results (empty if skip_per_file_analysis=True), or combined-only.
    """
    # Load original datasets to get true original column names
    Logger.Log("\n=== Loading original datasets from kfold files ===")
    original_datasets = _get_original_datasets_from_kfold()

    # Compute initial metrics once per dataset (PKL files derive from these; reuse in combined and per-file analysis)
    unique_dataset_names = list(
        {
            _extract_dataset_name_from_filename(os.path.basename(fp))
            for fp, _ in pkl_files_with_folds
        }
    )
    initial_metrics_by_dataset = _compute_initial_metrics_by_dataset(
        original_datasets, unique_dataset_names
    )

    # Step 1: Handle all files of the same dataset and type together (combined analysis)
    combined_df = _handle_combined_dataset_analysis(
        pkl_files_with_folds,
        original_datasets,
        initial_metrics_by_dataset=initial_metrics_by_dataset,
    )

    if skip_per_file_analysis:
        if output_csv_path:
            os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
            xlsx_path = output_csv_path.replace(".csv", ".xlsx")
            if os.path.isfile(xlsx_path):
                with pd.ExcelWriter(
                    xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace"
                ) as writer:
                    combined_df.to_excel(
                        writer, sheet_name="DatasetCombinedAuc", index=False
                    )
            else:
                combined_df.to_excel(
                    xlsx_path, index=False, sheet_name="DatasetCombinedAuc"
                )
            Logger.Log(f"\nResults saved to: {xlsx_path} (DatasetCombinedAuc only)")
        return combined_df

    # Step 2: Handle per-file analysis (reuse same initial_metrics_by_dataset)
    results_df = _handle_per_file_analysis(
        pkl_files_with_folds, initial_metrics_by_dataset=initial_metrics_by_dataset
    )

    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        xlsx_path = output_csv_path.replace(".csv", ".xlsx")
        results_df.to_excel(xlsx_path, index=False)
        Logger.Log(f"\nResults saved to: {xlsx_path}")
        try:
            aggregated_df = aggregate_auc_data(results_df)
            with pd.ExcelWriter(
                xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace"
            ) as writer:
                add_aggregated_sheet_with_correlation(
                    writer,
                    aggregated_df,
                    sheet_name="Aggregated",
                    excel_file_path=xlsx_path,
                )
                if len(combined_df) > 0:
                    combined_df.to_excel(
                        writer, sheet_name="DatasetCombinedAuc", index=False
                    )
                    Logger.Log(
                        f"Added 'DatasetCombinedAuc' sheet with {len(combined_df)} rows"
                    )
            Logger.Log(f"Added 'Aggregated' sheet with {len(aggregated_df)} datasets")
        except Exception as e:
            Logger.Warn(f"Could not add aggregated sheet: {e}")

    return results_df


def _analyze_single_pkl_feature_dependencies(file_path: str, fold_name: str) -> dict:
    """
    Analyze a single pkl file to check if generated features contain previous generated features.

    Returns a dictionary with feature dependency information.
    """
    # print(f"\n  Analyzing feature dependencies: {os.path.basename(file_path)} (from {fold_name})")

    # Load the dataframe
    df = pd.read_pickle(file_path)

    # Extract dataset name
    dataset_name = _extract_dataset_name_from_filename(os.path.basename(file_path))

    # Infer type from file path
    if "full_weight" in file_path:
        file_type = "full_weight"
    elif "random_walk" in file_path:
        file_type = "random_walk"
    else:
        file_type = "unknown"

    # Identify columns
    all_columns = list(df.columns)

    # Generated columns: last 5 columns before target
    num_generated = 5
    if len(all_columns) < num_generated + 1:
        Logger.Warn(
            f"Not enough columns in {file_path}. Expected at least {num_generated + 1} columns."
        )
        return None

    generated_columns = all_columns[
        -(num_generated + 1) : -1
    ]  # 5 columns before target

    # print(f"    Dataset: {dataset_name}")
    # print(f"    Generated columns: {generated_columns}")

    # Build results dictionary
    results = {
        "dataset_name": dataset_name,
        "type": file_type,
    }

    # For each generated feature, check if it contains any previous generated features
    for i in range(num_generated):
        feat_num = i + 1
        current_col_name = generated_columns[i]

        # Check if any previous generated column names appear in current column name
        contains_previous = False
        if i > 0:  # Only check if there are previous columns
            for prev_col_name in generated_columns[:i]:
                if prev_col_name in current_col_name:
                    contains_previous = True
                    # print(f"    gen_feat_{feat_num} contains previous feature: {prev_col_name}")
                    break

        results[f"gen_feat_{feat_num}_contains_generated_feature"] = contains_previous
        results[f"gen_feat_{feat_num}_name"] = current_col_name

    return results


def analyze_pkl_files_feature_dependencies(
    pkl_files_with_folds: List[Tuple[str, str]], output_csv_path: str = None
) -> pd.DataFrame:
    """
    Analyze pkl files to check if generated features contain previous generated features.

    Args:
        pkl_files_with_folds: list of tuples (file_path, fold_name)
        output_csv_path: path to save the CSV output (optional)

    Returns:
        DataFrame with feature dependency information
    """
    all_results = []

    for file_path, fold_name in pkl_files_with_folds:
        try:
            result = _analyze_single_pkl_feature_dependencies(file_path, fold_name)
            if result is not None:
                all_results.append(result)
        except Exception as e:
            Logger.Error(f"Error processing {file_path}", ex=e)
            import traceback

            traceback.print_exc()
            continue

    # Create DataFrame from results
    if len(all_results) == 0:
        Logger.Warn("No results collected")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_results)

    # Save to CSV if path provided
    if output_csv_path:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        # results_df.to_csv(output_csv_path, index=False)
        results_df.to_excel(output_csv_path.replace(".csv", ".xlsx"), index=False)
        Logger.Log(f"\nResults saved to: {output_csv_path}")

    return results_df
