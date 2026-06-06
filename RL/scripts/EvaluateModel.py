import glob
import os
import re
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PosixPath

from Data.Dataset import Dataset
from Properties import Properties
from RL.AgentUtils import get_new_log_folder_name, append_text_to_file, get_latest_trained_models
from RL.DatasetUtils import get_datasets_from_file, get_test_datasets_from_arg, get_value_from_argument
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.OuterEnvAgent import OuterEnvAgent
from RL.Stable.StableOuterEnvAgent import StableOuterEnvAgent
from RL.config import dataset_based_features_folder_path
from RL.logs.ExploreKitEnvLogger import EKLazyLogger
from RL.scripts.AnalyzePklAuc import get_real_cpu_count
from RL.scripts.CompareEvaluation import assert_gil_disabled
from RL.scripts.ScriptUtils import get_baseline_AUC_score, format_program_args

# Phase definitions: (phase_name, number_of_experiments, use_full_random)
_PHASES = (
    ('full_weight', 50, False),
    # ('random_walk', 5, True),
)

# Serializes concurrent appends to the per-fold inference_runtime.txt files.
_runtime_log_lock = threading.Lock()


def main():
    """
    You can either use "--log-folders-regex" flag, to use regex to find train log folders and use their weights and datasets.
    OR
    you can use "--outer-agent-weights", "--inner-agent-weights" and "--datasets-test-file" flags to get
    weights and datasets a specifically trained log folder for a particular experiment.
    :return:
    """
    print("Running script from:", os.path.abspath(__file__))

    log_folder_name = get_new_log_folder_name()
    log_folder_path = os.path.join('scripts/inferences', log_folder_name)

    experiment_inputs = _get_weights_and_datasets_from_args()
    # random_walk_log_folder_path = os.path.join(log_folder_path, 'random_walk')
    # full_weight_log_folder_path = os.path.join(log_folder_path, 'full_weight')
    inference_args = [(datasets, outer_agent_model_filepath, inner_agent_model_filepath, os.path.join(log_folder_path, fold_name), classifier_name)
                      for (fold_name, datasets, outer_agent_model_filepath, inner_agent_model_filepath, classifier_name) in experiment_inputs]
    
    experiment_note_filepath = os.path.join(log_folder_path, 'experiment_note.txt')
    append_text_to_file(format_program_args(), experiment_note_filepath)
    # Assert that all classifier_name in inference_args are equal to each other
    classifier_name = inference_args[0][-1]
    assert all(name == classifier_name for name in [args[-1] for args in inference_args]), \
            f"Inconsistent classifier_names found in inference_args: {classifier_name}"
    append_text_to_file(f"--classifier {classifier_name}", experiment_note_filepath)

    # Classifier is global and identical across folds (asserted above); set it once
    # before spawning worker threads.
    Properties.classifier = classifier_name

    num_workers = _get_num_workers()
    print(f'Using {num_workers} worker threads')

    # Each work unit trains its own classifier (e.g. RandomForest) many times during
    # inference. By default the classifier uses all cores (n_jobs=-1); with many
    # concurrent worker threads that massively oversubscribes the CPU and negates the
    # parallelism. Cap each classifier to a single core when running in parallel so
    # total CPU usage stays bounded by num_workers.
    if num_workers > 1:
        Properties.classifierNJobs = 1

    # Build a flat list of independent work units across folds, phases and datasets.
    # Each fold gets a single shared DatasetBasedFeatureCache, built sequentially up
    # front so the initial-attribute computation and cache-file serialization happen
    # once per fold rather than once per thread.
    work_units = []
    for datasets, outer_weights, inner_weights, fold_log_folder_path, _ in inference_args:
        shared_cache = DatasetBasedFeatureCache(datasets, dataset_based_features_folder_path)
        for dataset in datasets:
            for phase_name, num_experiments, use_full_random in _PHASES:
                work_units.append((dataset, phase_name, num_experiments, use_full_random,
                                   outer_weights, inner_weights, fold_log_folder_path, shared_cache))

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_unit = {executor.submit(_run_unit, *unit): unit for unit in work_units}
        for future in as_completed(future_to_unit):
            unit = future_to_unit[future]
            dataset, phase_name = unit[0], unit[1]
            try:
                future.result()
            except Exception as e:
                print(f'Work unit failed (dataset={dataset.name}, phase={phase_name}): {e}')

    print('Finish')

def _get_num_workers() -> int:
    num_workers_arg = get_value_from_argument('--num-workers', False, "Number of worker threads to use for inference")
    if num_workers_arg is not None:
        num_workers = max(1, int(num_workers_arg))
    else:
        num_workers = min(8, get_real_cpu_count() or 1)
    if num_workers > 1:
        assert_gil_disabled()
    return num_workers

def _get_weights_and_datasets_from_args() -> list[tuple[str, list[Dataset], str, str, str]]:
    """
    if --log-folders-regex is set, use regex to find log folders and use their weights and datasets
    else use --outer-agent-weights, --inner-agent-weights and --datasets-test-file to get weights and datasets
    :returns list contains tuples of (fold_name, datasets, outer_agent_model_filepath, inner_agent_model_filepath, classifier_name)
    """
    tuples = []
    log_folder_path_regex = get_value_from_argument('--log-folders-regex', False, "Regex for log folders to use for inference")
    if log_folder_path_regex is not None:
        for log_folder_path in glob.glob(log_folder_path_regex):
            if not os.path.isdir(log_folder_path):
                continue
            # if there's no png files, it means the training failed, skip the folder
            png_files = [f for f in os.listdir(log_folder_path) if f.endswith('.png')]
            if not png_files:
                print(f"No PNG files found in {log_folder_path}, skipping...")
                continue
            patten = re.compile(r"([a-zA-Z0-9_/]+\.[a-zA-Z0-9]+)")
            text = _read_all_from_file(os.path.join(log_folder_path, "program_info.txt"))
            classifier_name = _get_classifier_from_note(log_folder_path)
            res = patten.search(text)
            if res is not None:
                fold_name = res.group(0).split('/')[-1].split('.')[0]
                datasets = get_datasets_from_file(res.group(0).replace('train', 'test'))
                outer_agent_model_filepath, inner_agent_model_filepath = get_latest_trained_models(log_folder_path, include_cpu=True, include_gpu=True)
                tuples.append((fold_name, datasets, outer_agent_model_filepath, inner_agent_model_filepath, classifier_name))
    else:
        inner_agent_weights = get_value_from_argument('--inner-agent-weights', False, "Inner Env Agent's weights filepath")
        outer_agent_weights = get_value_from_argument('--outer-agent-weights', False, "Outer Env Agent's weights filepath")
        classifier_name = get_value_from_argument('--classifier', True, "Classifier to use for evaluation [RandomForest,DecisionTree,XGBoost]")
        datasets = get_test_datasets_from_arg(raise_error_if_not_exists=True)
        tuples.append(('fold_NO_FOLD_train', datasets, outer_agent_weights, inner_agent_weights, classifier_name))

    if len(tuples) == 0:
        raise Exception('No files found to run the experiment on')
    return tuples

def _run_unit(dataset: Dataset, phase_name: str, number_of_experiments: int, use_full_random: bool,
              outer_agent_weights: str, inner_agent_weights: str, fold_log_folder_path: str,
              dataset_based_feature_cache: DatasetBasedFeatureCache):
    """
    Runs inference for a single (dataset, phase) work unit using its own env/agent
    instances, so it can run concurrently with other units.

    For the 'full_weight' phase the trained weights are loaded (epsilon-greedy);
    for the 'random_walk' phase a pure-random walk is used for comparison.
    """
    phase_log_folder_path = os.path.join(fold_log_folder_path, phase_name)
    datasets = [dataset]

    print(f'Running inference: dataset={dataset.name}, phase={phase_name}, fold={fold_log_folder_path}')

    # Only the full-weight phase loads trained weights.
    inner_weights = inner_agent_weights if not use_full_random else None
    outer_weights = outer_agent_weights if not use_full_random else None

    inner_env_agent = InnerEnvWrapper(datasets, dataset_based_feature_cache, phase_log_folder_path,
                                      EKLazyLogger(phase_log_folder_path, 'inner'),
                                      optional_model_parameters_filepath=inner_weights)
    outer_env_agent = StableOuterEnvAgent(inner_env_agent, datasets, dataset_based_feature_cache, phase_log_folder_path,
                                          EKLazyLogger(phase_log_folder_path, 'outer'),
                                          EKLazyLogger(phase_log_folder_path, 'auc'),
                                          optional_model_parameters_filepath=outer_weights)

    try:
        start = time.time()
        outer_env_agent.inference(number_of_experiments, use_full_random=use_full_random)
        runtime = time.time() - start
        print(f'{phase_name} inference summary (dataset={dataset.name}): {runtime:.1f} seconds')
        with _runtime_log_lock:
            append_text_to_file(f'{phase_name} inference runtime [{dataset.name}]: {runtime:.1f} seconds',
                                os.path.join(fold_log_folder_path, 'inference_runtime.txt'))
    finally:
        outer_env_agent.env.close()
        inner_env_agent.env.close()
        del outer_env_agent.env
        del inner_env_agent.env
        del outer_env_agent
        del inner_env_agent


def _read_all_from_file(file_path: str) -> str:
    with open(file_path, 'r') as f:
        return '\n'.join([line for line in f.readlines() if line.strip()])

def _get_classifier_from_note(log_folder_path: str) -> str:
    path = Path(log_folder_path)
    note_path = os.path.join(path.as_posix(), 'program_info.txt')
    note_content = _read_all_from_file(note_path)
    if '--classifier' in note_content.lower():
        classifier_line = next((line for line in note_content.split('\n') if '--classifier' in line.lower()), '')
        classifier_name = classifier_line.split(' ')[-1].strip()
        return classifier_name
    else:
        raise Exception(f'Could not find classifier in note: {note_path}')


if __name__ == '__main__':
    main()
    # compare_auc_files()