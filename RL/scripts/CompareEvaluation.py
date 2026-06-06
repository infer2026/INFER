import glob
import os
import sys
from pathlib import PosixPath, Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from Properties import Properties
from RL.AgentUtils import append_text_to_file
from RL.DatasetUtils import get_value_from_argument
from RL.scripts.ScriptUtils import get_baseline_AUC_score
from RL.config import dataset_folders
from RL.scripts.Stats import relative_reduction_error
from RL.scripts.AnalyzePklAuc import analyze_all_pkl_files, analyze_pkl_files_feature_dependencies, get_real_cpu_count

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# if device == torch.device('cpu'): # not needed on server
#     import dataframe_image as dfi
#     from dataframe_image._matplotlib_table import TableMaker
#     import logging
#     logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)


def compare_auc_files(log_folder_path_regex: str):
    for log_folder_path in glob.glob(log_folder_path_regex):
        _set_classifier_from_note(log_folder_path)
        title = ('AUC comparison for folder: ' + log_folder_path.split('/')[-1] + '\n' +
                 _read_all_from_file(os.path.join(log_folder_path, 'experiment_note.txt')))
        latest_file_names = get_latest_files(log_folder_path)

        random_file = next(iter(f_name for f_name in latest_file_names if 'auc' in f_name.name), None)
        if random_file is None: continue
        full_weight_file = next(iter(f_name for f_name in latest_file_names if 'auc' in f_name.name and f_name.name != random_file.name), None)
        if full_weight_file is None: continue

        full_weight_file, random_file = full_weight_file.as_posix(), random_file.as_posix()
        df = _compare_files(full_weight_file, random_file)
        # _show_df_fig(df, log_folder_path, title)

        df.to_pickle(os.path.join(log_folder_path, 'comparison.pkl'))
        print('Compared AUC for experiment in folder: ', log_folder_path, '\n\n')

def _compare_files(full_weights_file, random_file) -> pd.DataFrame:
    """
    Compare the scores for each dataset between two files.
    Shows mean and standard deviation of scores for each dataset.
    """
    # Parse both files to get all scores (not just highest)
    full_weight_scores_data = parse_file_with_stats(full_weights_file)
    random_scores_data = parse_file_with_stats(random_file)

    all_datasets = set(full_weight_scores_data.keys()).union(set(random_scores_data.keys()))
    all_datasets = list(all_datasets)

    baseline_score_cache = get_baseline_AUC_score(dataset_folders, all_datasets)

    # Define result columns with new statistical measures
    results_cols = [
        'dataset', 'baseline_score',
        'rl_mean', 'rl_std','random_mean', 'random_std', 'mean_score_winner', 'mean_score_improvement', 'mean_score_diff',
        'rl_max_score', 'random_max_score', 'max_score_winner', 'max_score_improvement', 'max_score_diff'
    ]
    results = {col_name: [] for col_name in results_cols}

    for dataset_name in all_datasets:
        # Get scores data with fallback to empty arrays if dataset is missing
        full_weight_data = full_weight_scores_data.get(dataset_name, {'scores': [], 'max': float('-inf')})
        random_data = random_scores_data.get(dataset_name, {'scores': [], 'max': float('-inf')})
        baseline_score = baseline_score_cache.get(dataset_name)

        # Calculate statistics
        rl_scores = full_weight_data['scores']
        random_scores = random_data['scores']

        rl_mean = np.mean(rl_scores) if len(rl_scores) > 0 else float('-inf')
        rl_std = np.std(rl_scores) if len(rl_scores) > 0 else 0
        rl_max = full_weight_data['max']

        random_mean = np.mean(random_scores) if len(random_scores) > 0 else float('-inf')
        random_std = np.std(random_scores) if len(random_scores) > 0 else 0
        random_max = random_data['max']

        # Populate results
        results['dataset'].append(dataset_name)
        results['baseline_score'].append(baseline_score)

        results['rl_mean'].append(rl_mean)
        results['rl_std'].append(rl_std)
        results['rl_max_score'].append(rl_max)

        results['random_mean'].append(random_mean)
        results['random_std'].append(random_std)
        results['random_max_score'].append(random_max)
        
        # Determine winning model based on max scores
        rl_max_improvement = relative_reduction_error(baseline_score, rl_max)
        random_max_improvement = relative_reduction_error(baseline_score, random_max)
        if rl_max > random_max:
            results['max_score_winner'].append('RL model')
            results['max_score_improvement'].append(rl_max_improvement)
            results['max_score_diff'].append(rl_max_improvement - random_max_improvement)
        else:
            results['max_score_winner'].append('Random model')
            results['max_score_improvement'].append(random_max_improvement)
            results['max_score_diff'].append(random_max_improvement - rl_max_improvement)

        # Determine winning model based on mean scores
        rl_mean_improvement = relative_reduction_error(baseline_score, rl_mean)
        random_mean_improvement = relative_reduction_error(baseline_score, random_mean)
        if rl_mean > random_mean:
            results['mean_score_winner'].append('RL model')
            results['mean_score_improvement'].append(rl_mean_improvement)
            results['mean_score_diff'].append(rl_mean_improvement - random_mean_improvement)
        else:
            results['mean_score_winner'].append('Random model')
            results['mean_score_improvement'].append(random_mean_improvement)
            results['mean_score_diff'].append(random_mean_improvement - rl_mean_improvement)

    df = pd.DataFrame.from_dict(results)

    df = df.round(4)
    # Add % sign to improvement and diff columns
    df.rename(columns={'mean_score_improvement':'mean_score_improvement %',
                        'max_score_improvement':'max_score_improvement %',
                        'mean_score_diff':'mean_score_diff %',
                        'max_score_diff':'max_score_diff %'}, inplace=True)
    # df['mean_score_improvement'] = df['mean_score_improvement'].apply(lambda x: f"{x}%")
    # df['max_score_improvement'] = df['max_score_improvement'].apply(lambda x: f"{x}%")
    # df['mean_score_diff'] = df['mean_score_diff'].apply(lambda x: f"{x}%")
    # df['max_score_diff'] = df['max_score_diff'].apply(lambda x: f"{x}%")

    df.sort_values(by='mean_score_winner', ascending=False, inplace=True)
    return df

def _read_all_from_file(file_path: str, raise_if_not_exists = False) -> str:
    try:
        with open(file_path, 'r') as f:
            return '\n'.join([line for line in f.readlines() if line.strip()])
    except Exception as ex:
        if raise_if_not_exists:
            raise ex
        return ''


def _set_classifier_from_note(log_folder_path: str):
    path = Path(log_folder_path)
    note_path = os.path.join(path.as_posix(), 'experiment_note.txt')
    note_content = _read_all_from_file(note_path)
    if '--classifier' in note_content.lower():
        classifier_line = next((line for line in note_content.split('\n') if '--classifier' in line.lower()), '')
        Properties.classifier = classifier_line.split(' ')[-1].strip()
    else:
        raise Exception(f'Could not find classifier in note: {note_path}')

def _get_outer_agent_from_note(log_folder_path: str) -> str:
    path = Path(log_folder_path)
    note_path = os.path.join(path.as_posix(), 'experiment_note.txt')
    note_content = _read_all_from_file(note_path)
    if 'dqn' in note_content.lower():
        return 'DQN'
    elif 'ppo' in note_content.lower():
        return 'PPO'
    return 'Unknown'

def get_latest_files(files_folder: str) -> list[PosixPath]:
    ''' :returns folder names in descending order (latest first)'''
    directory = Path(files_folder)
    file_names = list(directory.rglob('*'))
    file_names = sorted(file_names, key=lambda path: path.stat().st_mtime, reverse=True)
    # file_names = list(posix_path.name for posix_path in file_names)
    return file_names

def parse_file_with_stats(file_path) -> dict[str, dict]:
    """
    Parse a file to extract all scores for each dataset.
    Returns a dictionary with the dataset name as the key and a dictionary containing:
    - 'scores': list of all scores for the dataset
    - 'max': the highest score for the dataset
    """
    dataset_scores = {}
    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith("ds:"):
                parts = line.split(",")
                dataset = parts[0].split(":")[1].strip()
                # Extract numerical scores
                scores = [float(p.strip()) for p in parts[1:] if p.strip().replace('.', '', 1).isdigit()]

                if len(scores) > 0:
                    if dataset not in dataset_scores:
                        dataset_scores[dataset] = {'scores': [], 'max': float('-inf')}

                    # Update max score if needed
                    max_score = max(scores)
                    if max_score > dataset_scores[dataset]['max']:
                        dataset_scores[dataset]['max'] = max_score
                    # Add all scores to the list
                    dataset_scores[dataset]['scores'].append(max_score)

    return dataset_scores

def _show_df_fig(df: pd.DataFrame, save_path: Optional[str], title: str = '', export_csv = False):

    df = df.round(4)
    if export_csv:
        df.to_csv(os.path.join(save_path, 'comparison.csv'))

    if 'dataframe_image' in sys.modules:
        # dfi.export(df, os.path.join(save_path, 'comparison.png'),max_cols=-1, table_conversion='matplotlib')
        # dfi.export(df, os.path.join(save_path, 'comparison.png'), max_cols=-1,table_conversion='selenium')
        pass

    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.axis('off')
    ax.axis('tight')
    ax.set_title(title, fontweight='bold')
    table = ax.table(cellText=df.values, colLabels=df.columns, loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.2, 1.2)  # scales cell width & height by 1.2×
    if save_path is not None:
        plt.savefig(os.path.join(save_path,'comparison_plt.png'), dpi=500, bbox_inches='tight')
        print("saved figure to:", os.path.join(save_path,'comparison_plt.png'))
    plt.show()
    plt.close()


def collect_and_analyze_fold_pkl_files(log_folder_parent_path_regex: str):
    """
    Iterate through fold directories, collect all pkl files from full_weight and random_walk folders,
    and analyze their structure by showing columns.

    Expected structure: /log_20250827_sek154f5/fold_1_train/full_weight/*.pkl
                       /log_20250827_sek154f5/fold_1_train/random_walk/*.pkl
    """
    for log_folder_parent_path in glob.glob(log_folder_parent_path_regex):
        print(f"\n=== Analyzing folder: {log_folder_parent_path} ===")

        # Set classifier and outer agent from parent note
        outer_agent_model_name = _get_outer_agent_from_note(log_folder_parent_path)
        _set_classifier_from_note(log_folder_parent_path)
        print(f"Using classifier: {Properties.classifier}")

        full_weight_files = []
        random_walk_files = []

        # Find all fold directories
        fold_pattern = os.path.join(log_folder_parent_path, 'fold_*_train')
        fold_dirs = glob.glob(fold_pattern)

        if not fold_dirs:
            print(f"No fold directories found matching pattern: {fold_pattern}")
            continue

        print(f"Found {len(fold_dirs)} fold directories:")

        for fold_dir in sorted(fold_dirs):
            fold_name = os.path.basename(fold_dir)
            print(f"\n--- Processing {fold_name} ---")

            # Collect full_weight pkl files
            full_weight_dir = os.path.join(fold_dir, 'full_weight')
            if os.path.exists(full_weight_dir):
                fw_pkl_files = glob.glob(os.path.join(full_weight_dir, '*.pkl'))
                full_weight_files.extend([(f, fold_name) for f in fw_pkl_files])
                # print(f"  full_weight: {len(fw_pkl_files)} pkl files")
            else:
                print(f"  full_weight directory not found: {full_weight_dir}")

            # Collect random_walk pkl files
            random_walk_dir = os.path.join(fold_dir, 'random_walk')
            if os.path.exists(random_walk_dir):
                rw_pkl_files = glob.glob(os.path.join(random_walk_dir, '*.pkl'))
                random_walk_files.extend([(f, fold_name) for f in rw_pkl_files])
                # print(f"  random_walk: {len(rw_pkl_files)} pkl files")
            else:
                print(f"  random_walk directory not found: {random_walk_dir}")

        # Analyze pkl files and show columns
        print(f"\n=== Summary for {log_folder_parent_path} ===")
        print(f"Total full_weight pkl files: {len(full_weight_files)}")
        print(f"Total random_walk pkl files: {len(random_walk_files)}")

        # Combine full_weight and random_walk files for combined analysis
        # Interleave pairs so matching files are adjacent (full_weight first, then random_walk)
        combined_files = []
        
        # Sort files by dataset name to ensure matching pairs
        full_weight_files_sorted = sorted(full_weight_files, key=lambda x: os.path.basename(x[0]))
        random_walk_files_sorted = sorted(random_walk_files, key=lambda x: os.path.basename(x[0]))
        
        # Create a dict for quick lookup of random_walk files by dataset name
        rw_dict = {}
        for file_path, fold_name in random_walk_files_sorted:
            dataset_name = os.path.basename(file_path)
            key = (dataset_name, fold_name)
            rw_dict[key] = (file_path, fold_name)
        
        # Interleave: for each full_weight file, add it and its matching random_walk file
        for fw_path, fw_fold in full_weight_files_sorted:
            dataset_name = os.path.basename(fw_path)
            key = (dataset_name, fw_fold)
            
            # Add full_weight file
            combined_files.append((fw_path, fw_fold))
            
            # Add matching random_walk file if it exists
            if key in rw_dict:
                combined_files.append(rw_dict[key])
                # Remove from dict so we don't add it again later
                del rw_dict[key]
        
        # Add any remaining random_walk files that didn't have a matching full_weight
        for rw_path, rw_fold in rw_dict.values():
            combined_files.append((rw_path, rw_fold))
        
        # Perform combined AUC analysis
        
        if not combined_files:
            print(f"No combined files found for {log_folder_parent_path}")
            os.exit(1)
        
        print("\n=== Combined AUC Analysis (full_weight + random_walk) ===")
        print(f"Analyzing {len(combined_files)} pkl files with incremental AUC calculation...")
        
        # folder_name = Path(log_folder_parent_path).name
        csv_output_path = os.path.join(log_folder_parent_path, 
            f'auc_analysis_{Properties.classifier}_{outer_agent_model_name}_combined.csv')
        csv_output_path2 = os.path.join(log_folder_parent_path, 
            f'auc_analysis_{Properties.classifier}_{outer_agent_model_name}_names_combined.csv')
        
        try:
            results_df = analyze_all_pkl_files(combined_files, csv_output_path)
            analyze_pkl_files_feature_dependencies(combined_files, csv_output_path2)

            print(f"\nCombined AUC Analysis completed. Results shape: {results_df.shape}")
            print(f"Combined AUC Results saved to: {csv_output_path}")
            print(f"Combined Feature Dependencies Results saved to: {csv_output_path2}")
        except Exception as e:
            print(f"Error during combined AUC analysis: {e}")
            import traceback
            traceback.print_exc()


def assert_gil_disabled():
    if sys.version_info < (3, 14):
        print("Need CPython 3.14+", file=sys.stderr)
        sys.exit(1)
    if not hasattr(sys, "_is_gil_enabled"):
        print("Not a free-threaded build", file=sys.stderr)
        sys.exit(1)
    if sys._is_gil_enabled():
        print("GIL enabled", file=sys.stderr)
        sys.exit(1)
    print("Free-threaded OK:", sys.version)
    print("Cpu count:", get_real_cpu_count())


if __name__ == "__main__":
    # Enter regex of a folder that contains "full_weight" and "random_walk".
    # The comare_auc_files saves a comparison in this folder.
    log_folder_path_regex = 'scripts/inferences/log_20250820*/*'
    # compare_auc_files(log_folder_path_regex)
    assert_gil_disabled()


    log_folder_parent_path_regex = 'scripts/inferences/log_20260225_i*'
    # compare_auc_files_from_pickle(log_folder_parent_path_regex)
    # compare_auc_files_from_pickle_fold_exp(log_folder_parent_path_regex)
    print(f"{os.getcwd()}")
    log_folder_parent_path_regex = get_value_from_argument('--log_folder_parent_path_regex', False)
    if log_folder_parent_path_regex is None:
        log_folder_parent_path_regex = 'scripts/inferences/log_20260219_gc*'
    collect_and_analyze_fold_pkl_files(log_folder_parent_path_regex)