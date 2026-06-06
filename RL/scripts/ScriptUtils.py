# from functools import cache
import os
import sys
from typing import Optional

from Data.Dataset import Dataset
from Properties import Properties
from RL.DatasetUtils import get_datasets, get_dataset, get_datasets_by_name
from RL.Env.FeaturesCache.DatasetScoreCache import DatasetScoreCache

# @cache
def get_baseline_AUC_score(datasets_folder_paths: list[str], dataset_names: Optional[list[str]]) -> dict[str, float]:
    dataset_score_cache_filepath = 'scripts/inferences'
    datasets: list[Dataset] = []
    if dataset_names is not None and len(dataset_names) > 0:
        for datasets_folder_path in datasets_folder_paths:
            datasets.extend(get_datasets_by_name(datasets_folder_path, dataset_names))
    else:
        for datasets_folder_path in datasets_folder_paths:
            datasets.extend(get_datasets(datasets_folder_path, arff=True, csv=True, dat=True))
    dataset_score_cache = DatasetScoreCache(dataset_score_cache_filepath, datasets)
    return dataset_score_cache._initial_dataset_scores

def format_program_args() -> str:
    """
    Returns the command line arguments with each argument on a new line.
    When a flag is followed by a value, they are kept on the same line.
    """
    if len(sys.argv) == 1:
        return "No arguments have been passed."

    args = sys.argv[1:]
    result = []
    i = 0

    while i < len(args):
        if args[i].startswith('-') and i + 1 < len(args) and not args[i + 1].startswith('-'):
            result.append(f"{args[i]} {args[i + 1]}")
            i += 2
        else:
            result.append(args[i])
            i += 1
    
    slurm_job_id = os.environ.get("SLURM_JOB_ID")  # noqa: F821
    if slurm_job_id is not None:
        result.append(f"SLURM_JOB_ID {slurm_job_id}")

    return '\n'.join(result)