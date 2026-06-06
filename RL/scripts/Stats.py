import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats.contingency import association

from Data.Dataset import Dataset
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from RL.AgentUtils import load_checkpoint, load_model_if_path_exists, model_checkpoint
from RL.DatasetUtils import get_datasets_by_name
from RL.PlotUtils import plot
from RL.config import dataset_folders
from RL.scripts.ScriptUtils import get_baseline_AUC_score

def relative_reduction_error(original_auc: float, new_auc: float):
    if original_auc == 1.0:
        return 100.0
    return 100 * ((1 - original_auc) - (1 - new_auc))/(1 - original_auc)

def _get_auc_file_data(auc_log_filepath: str) -> dict[str, list[list[float]]]:
    """
    Parse the log content into a dictionary
    :returns dict of {ds_name -> [[exp1_auc1, exp1_auc2, ...], [exp2_auc1, exp2_auc2, ...]]}
    """
    data = {}
    line_pattern = re.compile(r"ds: ([^,]+), (.+)")
    auc_values_pattern = re.compile(r"\d+\.\d+")
    f = open(auc_log_filepath, 'r')
    for line in f.readlines():
        match = line_pattern.match(line)
        if match:
            dataset = match.group(1)
            auc_values = list(map(float, auc_values_pattern.findall(match.group(2))))
            if dataset not in data:
                data[dataset] = []
            data[dataset].append(auc_values)

    f.close()
    return data

def auc_log_plot_per_dataset(auc_log_filepath: str):
    """
    plot the AUC score per dataset along the training process
    """
    data = _get_auc_file_data(auc_log_filepath)
    max_len = max(len(exp) for exp in data.values())
    baseline_y_values = {}
    for ds_name, exp in data.items():
        baseline_y_values[ds_name] = min(value for values in exp for value in values)
    y_values = {}
    for ds_name, exp in data.items():
        y_values[ds_name] = [values[-1]/baseline_y_values[ds_name] for values in exp]

    padded_data = {ds_name: ([np.nan] * (max_len - len(exp)) + exp) for ds_name, exp in y_values.items()}
    x_values = list(range(max_len))
    legends = list(padded_data.keys())
    # plot(x_values, list(padded_data.values()), x_label='experiment number', y_label='AUC', file_prefix='',
    #      title='AUC per ds', legends=legends)
    for ds_name, values in padded_data.items():
        plot(list(range(len(values))), values, x_label='experiment number', y_label='AUC', file_prefix='',
         title='AUC of ' + ds_name, legends=legends)

def auc_log_stats(auc_log_filepath: str):
    """
    Calc the next stats on the log AUC file:
    - How many experiments for every dataset
    - the percentage of improvement comparing to original AUC (take the maximum between the AUC)
    - The percentage of experiments where we improved against the original AUC
    - The percentage of experiments where the last one was better than the first one
    - Max and mean of AUC improvement for every dataset.
    - median, 25th percentile, and 75th percentile of AUC improvements
    :return:
    """
    # Parse the log content into a dictionary
    data = _get_auc_file_data(auc_log_filepath)
    original_auc_dict = get_baseline_AUC_score(dataset_folders, None)

    # Process the parsed data
    results = []

    for dataset, experiments in data.items():
        all_aucs = [auc for exp in experiments for auc in exp]
        num_experiments = sum(len(exp) for exp in experiments)
        original_auc = original_auc_dict[dataset]
        max_auc = max(all_aucs)

        improved_count = sum(1 for auc in all_aucs if auc > original_auc)
        improved_percentage = (improved_count / num_experiments) * 100

        last_better_than_first = sum(1 for exp in experiments if exp[-1] > exp[0])
        last_vs_first_percentage = (last_better_than_first / len(experiments)) * 100

        auc_differences = [relative_reduction_error(original_auc, auc) for auc in all_aucs if auc > original_auc]
        max_improvement = max(auc_differences, default=0)
        mean_improvement = sum(auc_differences) / len(auc_differences) if auc_differences else 0

        # Calculate median, 25th, and 75th percentile
        median_improvement = np.median(auc_differences) if auc_differences else 0
        percentile_25 = np.percentile(auc_differences, 25) if auc_differences else 0
        percentile_75 = np.percentile(auc_differences, 75) if auc_differences else 0

        results.append({
            "Dataset": dataset,
            "Num Experiments": num_experiments,
            "% Experiments Improved": improved_percentage,
            "% Last > First": last_vs_first_percentage,
            "Max AUC Improvement": max_improvement,
            "Mean AUC Improvement": mean_improvement,
            "Median AUC Improvement": median_improvement,
            "25th Percentile AUC Improvement": percentile_25,
            "75th Percentile AUC Improvement": percentile_75
        })

    # Convert to DataFrame and display
    results_df = pd.DataFrame(results)
    print(results_df.to_markdown())

def print_checkpoint_stats(checkpoint_filepath: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cp = load_checkpoint(checkpoint_filepath, device)
    if cp is not None:
        _show_stats(cp)
    else:
        model = load_model_if_path_exists(checkpoint_filepath, device)
        if model is not None:
            print("Checkpoint is model weights")
        else:
            print("checkpoint is not of type model_checkpoint nor weights")
    return
    # checkpoint_basepath = "../runs/weights/"
    # directory = Path(checkpoint_basepath)
    #
    # for filepath in directory.iterdir():
    #     if not filepath.is_file() or 'pth' not in filepath.name.casefold():
    #         continue
    #     cp = load_checkpoint(filepath.as_posix(), device)
    #     if cp is not None:
    #         if not cp.finished:
    #             print(filepath.as_posix())
    # show_stats(checkpoint_filepath, device)

def _show_stats(cp: model_checkpoint):
    print(f'Stats: {cp.epoch=}, {len(cp.rewards)=}, {cp.finished=}, {cp.epsilon_decay=}')
    plot(cp.episode_number, cp.rewards, 'Episode', 'Reward',
         file_prefix='', title='rewards', folder_to_save=None)

    losses = cp.losses
    plot(list(range(len(losses))), losses, 'Step', 'Loss',
         file_prefix='', title='loss', folder_to_save=None, legends=None,
         xlim=None, ylim=(0, 3 * np.median(losses)), linear_scale=False)

#region Stats_On_Evaluation
def _get_stats_from_dataset_based_attributes(dataset: Dataset) -> dict:
    dba = DatasetBasedAttributes()
    attributes = dba.getDatasetBasedFeatures(dataset, '')
    relevant_attrs = {'maxAUC','minAUC','avgAUC','stdevAUC','maxLogLoss','minLogLoss','avgLogLoss','stdevLogLoss',
                      'maxIGVal','minIGVal','avgIGVal','stdevIGVal','discreteAttsMaxIGVal','discreteAttsMinIGVal',
                      'discreteAttsAvgIGVal','discreteAttsStdevIGVal','numericAttsMaxIGVal','numericAttsMinIGVal',
                      'numericAttsAvgIGVal','numericAttsStdevIGVal','maxPairedTTestValueForNumericAttributes',
                      'minPairedTTestValueForNumericAttributes','avgPairedTTestValueForNumericAttributes',
                      'stdevPairedTTestValueForNumericAttributes','maxChiSquareValueforDiscreteAttributes',
                      'minChiSquareValueforDiscreteAttributes','avgChiSquareValueforDiscreteAttributes',
                      'stdevChiSquareValueforDiscreteAttributes','maxChiSquareValueforDiscreteAndDiscretizedAttributes',
                      'minChiSquareValueforDiscreteAndDiscretizedAttributes','avgChiSquareValueforDiscreteAndDiscretizedAttributes',
                      'stdevChiSquareValueforDiscreteAndDiscretizedAttributes'}
    stats = {}
    for attr in attributes.values():
        if attr.attributeName in relevant_attrs:
            if attr.value == -1:
                stats[attr.attributeName] = 0
            else:
                stats[attr.attributeName] = attr.value
    return stats

def _get_stats_on_dataset(dataset: Dataset) -> dict:
    """
    Calculate comprehensive feature distribution statistics
    """
    # Remove target column for feature analysis
    features_df = dataset.getAllColumns(False)

    distribution_stats = {
        'feature_skewness': [],
        'feature_kurtosis': [],
        'feature_normality': [],
        'feature_ranges': [],
        'feature_distinct_values': [],
        'feature_concentration': []
    }

    for column in features_df.columns:
        series = features_df[column]

        if pd.api.types.is_float_dtype(series):
            # Skewness: measure of distribution asymmetry
            # positive -> right tail is longer
            # negative -> left tail is longer
            # 0 -> symmetric
            skewness = series.skew()

            # Kurtosis: measure of "tailedness"
            # positive -> heavy tails
            # negative -> light tails
            # 0 -> normal distribution
            kurtosis = series.kurtosis()

            # Normality test (Shapiro-Wilk)
            # Returns p-value, smaller means less likely to be normal
            if len(series) < 5000:  # Shapiro-Wilk has sample size limitation
                from scipy import stats
                _, normality_p = stats.shapiro(series.dropna())
            else:
                normality_p = None

            # Range information
            value_range = {
                'min': series.min(),
                'max': series.max(),
                'iqr': series.quantile(0.75) - series.quantile(0.25)  # Interquartile range
            }

            # Number of distinct values
            distinct_count = series.nunique()

            # Concentration metrics
            concentration = {
                'variance': series.var(),
                'coefficient_variation': series.std() / series.mean() if series.mean() != 0 else None
            }

        else:  # Categorical features
            skewness = None
            kurtosis = None
            normality_p = None
            value_range = {
                'min': None,
                'max': None,
                'iqr': None
            }
            distinct_count = series.nunique()

            # Calculate entropy for categorical variables
            value_counts = series.value_counts(normalize=True)
            from scipy.stats import entropy
            concentration = {
                'entropy': entropy(value_counts),
                'gini': 1 - (value_counts ** 2).sum()  # Gini impurity
            }

        distribution_stats['feature_skewness'].append(skewness)
        distribution_stats['feature_kurtosis'].append(kurtosis)
        distribution_stats['feature_normality'].append(normality_p)
        distribution_stats['feature_ranges'].append(value_range)
        distribution_stats['feature_distinct_values'].append(distinct_count)
        distribution_stats['feature_concentration'].append(concentration)

    # Calculate aggregate statistics
    summary_stats = {
        'avg_skewness': np.nanmean([s for s in distribution_stats['feature_skewness'] if s is not None]),
        'max_skewness': np.nanmax([s for s in distribution_stats['feature_skewness'] if s is not None]),
        'min_skewness': np.nanmin([s for s in distribution_stats['feature_skewness'] if s is not None]),
        'avg_kurtosis': np.nanmean([k for k in distribution_stats['feature_kurtosis'] if k is not None]),
        'max_kurtosis': np.nanmax([k for k in distribution_stats['feature_kurtosis'] if k is not None]),
        'min_kurtosis': np.nanmin([k for k in distribution_stats['feature_kurtosis'] if k is not None]),
        'normal_features_ratio': np.mean([p > 0.05 if p is not None else False
                                          for p in distribution_stats['feature_normality']]),
        'avg_distinct_values': np.mean(distribution_stats['feature_distinct_values']),
        'highly_skewed_features': sum(abs(s) > 1 if s is not None else False
                                      for s in distribution_stats['feature_skewness']),
        'highly_concentrated_features': sum(c.get('coefficient_variation', 0) > 1
                                            if isinstance(c.get('coefficient_variation'), (int, float)) else False
                                            for c in distribution_stats['feature_concentration'])
    }

    return summary_stats

def _get_stats_on_datasets(ds_names: list[str]) -> pd.DataFrame:
    stats_cols = ['dataset', 'num_rows', 'num_discrete_feat', 'num_continuous_feat', 'class_imbalance_ratio']
    stats_cols = {col:[] for col in stats_cols}

    datasets: list[Dataset] = []
    for datasets_folder_path in dataset_folders:
        datasets.extend(get_datasets_by_name(datasets_folder_path, ds_names))

    for dataset in datasets:
        stats_cols['dataset'].append(dataset.name)
        stats_cols['num_rows'].append(dataset.df.shape[0])
        stats_cols['num_discrete_feat'].append(len(dataset.getAllColumnsOfType(pd.api.types.is_integer_dtype, False)))
        stats_cols['num_continuous_feat'].append(len(dataset.getAllColumnsOfType(pd.api.types.is_float_dtype, False)))
        target_col = dataset.getTargetClassColumn().value_counts()
        stats_cols['class_imbalance_ratio'].append(round(target_col.min() / target_col.max(), 6))

        dataset_stats = _get_stats_on_dataset(dataset)
        dataset_stats.update(_get_stats_from_dataset_based_attributes(dataset))
        for stat_name, stat in dataset_stats.items():
            stats_cols.setdefault(stat_name, []).append(stat)

    df = pd.DataFrame.from_dict(stats_cols)
    return df

from scipy.stats import pointbiserialr, spearmanr, kendalltau
from sklearn.feature_selection import mutual_info_classif, f_classif

def calculate_correlations(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    correlation_data = []

    for col in df.columns:
        if col in ['dataset', target_col]:
            continue

        # Convert data to numeric if needed
        x = pd.to_numeric(df[col], errors='raise')

        # Map unique values in target column to integers (0, 1, 2, etc)
        try:
            y = pd.factorize(df[target_col])[0]
        except Exception as e:
            raise Exception(f'Failed to convert target column {target_col} to integer: {str(e)}')

        if x.isnull().any():
            raise Exception(f'Column {col} contains NaN values')

        # Point-biserial correlation
        pb_corr, pb_pval = pointbiserialr(x, y)
        rho_corr, rho_pval = spearmanr(x, y)
        tau_corr, tau_pval = kendalltau(x, y)

        # ANOVA F-score
        # try:
        #     groups = [x[y == val] for val in y.unique()]
        f_stat, f_pval = f_classif(x.values.reshape(-1, 1), y)
        # except:
        #     f_stat, f_pval = np.nan, np.nan

        # Mutual Information
        mi_score = mutual_info_classif(x.values.reshape(-1, 1), y, random_state=42)[0]

        # Cramer's V
        try:
            v_corr = association(np.hstack([x.values.reshape(-1, 1), y.reshape(-1, 1)]), method="cramer")
        except:
            v_corr = np.nan

        correlation_data.append({
            'Feature': col,
            'Pointbiserial_Correlation': pb_corr,
            'Pointbiserial_P_Value': pb_pval,
            'spearmanr_corr': rho_corr,
            'spearmanr_pval': rho_pval,
            'tau_corr': tau_corr,
            'tau_pval': tau_pval,
            'ANOVA_F_Score': f_stat,
            'ANOVA_P_Value': f_pval,
            'Mutual_Information': mi_score,
            'Cramer_V': v_corr,
        })

    return pd.DataFrame(correlation_data)

def find_correlated_stats_to_winning_model_in_evaluation():
    dfs = []
    log_folder_path_regex = 'scripts/inferences/log_2025060[58]*'
    for log_folder_path in glob.glob(log_folder_path_regex):
        evaluations_df = pd.read_pickle(os.path.join(log_folder_path, 'comparison.pkl'))
        dataset_names = evaluations_df['dataset'].unique()
        stats_df = _get_stats_on_datasets(dataset_names)
        df = evaluations_df[['dataset', 'winning_model']].merge(stats_df, on='dataset', how='left',
                                                                validate='one_to_one')

        dfs.append(df)

    combined_df = pd.concat(dfs, ignore_index=True)
    correlations_df = calculate_correlations(combined_df, 'winning_model')
    print(correlations_df.sort_values('Mutual_Information', ascending=False).to_markdown())

# endregion

def main():
    # checkpoint_filepath = "runs/log_20250603_w5i6bhsd/DQN_StableOuterAgent_cuda_w5i6bhsd_checkpoint.pth"
    # print_checkpoint_stats(checkpoint_filepath)

    # auc_log_filepath = "/home/name/RL/runs/log_20250603_w5i6bhsd/log_auc_14:15_03:21.txt"
    # auc_log_stats(auc_log_filepath)
    # auc_log_plot_per_dataset(auc_log_filepath)
    find_correlated_stats_to_winning_model_in_evaluation()

if __name__ == '__main__':
    main()