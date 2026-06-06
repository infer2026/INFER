import os
import glob
from os.path import join
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ScriptUtils import get_baseline_AUC_score
from CompareEvaluation import parse_file_with_stats
from RL.config import dataset_folders
from RL.scripts.Stats import relative_reduction_error


def _get_evaluator_auc_scores(evaluator_folder_path:str) -> dict[str, dict[str, list[float]]]:
    """:returns a dictionary of dictionaries, where the first key is the dataset name and the second key is
    a list of mean/max scores for each run."""
    run_folders = glob.glob(join(evaluator_folder_path, "run_*"))
    run_folders.sort(key=lambda x: int(x.split('_')[-1]))  # Sort by the numeric part
    print(f"Found {len(run_folders)} run folders")

    # Dictionary to store data for each run
    runs_data = {}

    for folder in run_folders:
        run_number = int(folder.split('_')[-1])
        auc_files = glob.glob(os.path.join(folder, "*auc*"))

        if auc_files:
            auc_file = auc_files[0]
            runs_data[run_number] = parse_file_with_stats(auc_file)
            # print(f"Loaded data from {auc_file}")
        else:
            print(f"No AUC log files found in {folder}")

    # Get all unique dataset names
    all_datasets = set()
    for run_data in runs_data.values():
        all_datasets.update(run_data.keys())

    # Initialize metrics dictionary
    datasets_metrics = { dataset: { 'run_numbers': [], 'max_scores': [], 'mean_scores': [] }
                         for dataset in all_datasets}

    # Populate metrics
    for run_number, run_data in sorted(runs_data.items()):  # Ensure numerical order by run_number
        for dataset in all_datasets:
            datasets_metrics[dataset]['run_numbers'].append(run_number)

            # if dataset in run_data:
            datasets_metrics[dataset]['max_scores'].append(run_data[dataset]['max'])
            datasets_metrics[dataset]['mean_scores'].append(np.mean(run_data[dataset]['scores']))
            # else:
            #     datasets_metrics[dataset]['max_scores'].append(np.nan)
            #     datasets_metrics[dataset]['mean_scores'].append(np.nan)
    return datasets_metrics

def plot_evaluator_auc_scores(evaluator_folder_path:str):

    datasets_metrics = _get_evaluator_auc_scores(evaluator_folder_path)

    # Plot max scores for each dataset
    plt.figure(figsize=(12, 8))

    for dataset, metrics in datasets_metrics.items():
        run_numbers = metrics['run_numbers']
        max_scores = metrics['max_scores']
        plt.plot(run_numbers, max_scores, marker='o', label=dataset)

    plt.xlabel('Run Number')
    plt.ylabel('Max Score')
    plt.title('Max Score per Dataset for Each Iteration')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='best', bbox_to_anchor=(1.05, 1), ncol=1)
    plt.tight_layout()
    # plt.savefig('max_score_by_run.png', dpi=300)
    plt.show()

    # Plot mean scores for each dataset
    plt.figure(figsize=(12, 8))

    for dataset, metrics in datasets_metrics.items():
        run_numbers = metrics['run_numbers']
        mean_scores = metrics['mean_scores']
        plt.plot(run_numbers, mean_scores, marker='o', label=dataset)

    plt.xlabel('Run Number')
    plt.ylabel('Mean Score')
    plt.title('Mean Score per Dataset for Each Iteration')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='best', bbox_to_anchor=(1.05, 1), ncol=1)
    plt.tight_layout()
    # plt.savefig('mean_score_by_run.png', dpi=300)
    plt.show()

def plot_evaluator_rre_improvements_from_auc_file(evaluator_folder_path: str):
    datasets_metrics = _get_evaluator_auc_scores(evaluator_folder_path)
    baseline_scores = get_baseline_AUC_score(dataset_folders, list(datasets_metrics.keys()))

    iterations = len(next(iter(datasets_metrics.values()))['run_numbers'])
    mean_rre_improvements = []
    max_rre_improvements = []

    for i in range(iterations):
        iteration_mean_rres = []
        iteration_max_rres = []

        for dataset, metrics in datasets_metrics.items():
            baseline = baseline_scores[dataset]
            mean_score = metrics['mean_scores'][i]
            max_score = metrics['max_scores'][i]

            iteration_mean_rres.append(relative_reduction_error(baseline, mean_score))
            iteration_max_rres.append(relative_reduction_error(baseline, max_score))

        mean_rre_improvements.append(np.mean(iteration_mean_rres))
        max_rre_improvements.append(np.mean(iteration_max_rres))

    # Plot mean RRE improvements
    plt.figure(figsize=(12, 8))
    plt.plot(mean_rre_improvements, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('Mean RRE Improvement')
    plt.title('Mean RRE Improvements Over Iterations')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Plot max RRE improvements
    plt.figure(figsize=(12, 8))
    plt.plot(max_rre_improvements, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('Max RRE Improvement')
    plt.title('Max RRE Improvements Over Iterations')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_evaluator_rre_improvements_from_job_output(log_file_path: str):
    """Reads the job output file and plots RRE mean and max improvements over iterations."""
    # Read the file content
    with open(log_file_path, 'r') as file:
        content = file.read()

    # Extract RRE values using regex
    mean_regex = re.compile(r'Last rre mean improvement: ([-\d.]+)')
    max_regex = re.compile(r'Last rre max improvement: ([-\d.]+)')
    mean_improvements = [float(x) for x in mean_regex.findall(content)]
    max_improvements = [float(x) for x in max_regex.findall(content)]

    # Plot RRE mean improvements
    plt.figure(figsize=(12, 8))
    plt.plot(mean_improvements, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('RRE Mean Improvement')
    plt.title('RRE Mean Improvements Over Iterations')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Plot RRE max improvements
    plt.figure(figsize=(12, 8))
    plt.plot(max_improvements, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('RRE Max Improvement')
    plt.title('RRE Max Improvements Over Iterations')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    # plot_evaluator_auc_scores("runs/log_20250701_q66hiv5k/evaluator")
    # plot_evaluator_rre_improvements_from_auc_file("runs/log_20250701_q66hiv5k/evaluator")
    plot_evaluator_rre_improvements_from_job_output("jobs_outputs/job-5025345.out")