import argparse
import os
from pathlib import Path
from typing import Optional

from Data.Dataset import Dataset
from Utils.Loader import Loader
from Utils.Logger import Logger

MAX_FEATURES = 60

def _is_valid_dataset(dataset: Dataset) -> bool:
    return (dataset is not None) and (4 <= dataset.df.shape[1] - 1 <= MAX_FEATURES) and (dataset.df.shape[0] >= 500)

def get_dataset(dataset_filepath) -> Optional[Dataset]:
    try:
        loader = Loader()
        randomSeed = 42
        if dataset_filepath.endswith('.arff'):
            dataset = loader.read_arff2(dataset_filepath)
        elif dataset_filepath.endswith('.csv'):
            dataset = loader.readCsv(dataset_filepath, randomSeed, 0.66)
        elif dataset_filepath.endswith('.dat'):
            dataset = loader.readDat(dataset_filepath, randomSeed, 0.66)
        else:
            dataset = None

        if not _is_valid_dataset(dataset):
            if dataset is not None:
                Logger.Warn(f"Skipping dataset {dataset} because it is too small {dataset.df.shape[0]} "
                            f"or has irrelevant num of features {dataset.df.shape[1]}")
            return None
        return dataset
    except:
        Logger.Error(f"Error loading dataset {dataset_filepath}")
        raise
    
def get_datasets_by_name(datasets_folder_filepath: str, dataset_names: list[str]) -> list[Dataset]:
    datasets: dict[str, Dataset] = {}
    directory = Path(datasets_folder_filepath)
    filepaths = list(directory.iterdir())
    for dataset_name in dataset_names:
        matching_files = [f for f in filepaths if dataset_name.casefold() in f.stem.casefold()]
        if len(matching_files) == 0:
            arff_filepath = get_arff_dataset_by_name(filepaths, dataset_name)
            matching_files = [arff_filepath] if arff_filepath is not None else []
        for filepath in matching_files:
            dataset = get_dataset(filepath.as_posix())
            if (dataset is not None) and (dataset.name.casefold() == dataset_name.casefold()):
                if dataset.name in datasets:
                    filename = filepath.name
                    dataset.name = filename.split('.')[0]
                    if dataset.name in datasets:
                        raise Exception(f'Dataset {dataset.name} already exists')
                datasets[dataset.name] = dataset

    return list(datasets.values())

def get_arff_dataset_name_by_attribute(arff_filepath: Path) -> Optional[str]:
    """ returns the arff name according to the @relation attribute  """
    with open(arff_filepath, 'r') as arff_file:
        for line in arff_file:
            if line.casefold().startswith('@relation'):
                words = line.split(' ')
                if len(words) == 2:
                    return words[1].strip("'\r\n\t\",-")
                else:
                    print("Found @relation attribute that doesn't match the regex: " + line)
                return None
    return None

def get_arff_dataset_by_name(arffs_filepaths: list[Path], dataset_name: str) -> Optional[Path]:
    """ returns the arff file path whose name according to the @relation attribute matching dataset name """
    for filepath in arffs_filepaths:
        if filepath.suffix != '.arff':
            continue
        with open(filepath, 'r') as arff_file:
            for line in arff_file:
                if line.startswith('@relation'):
                    if dataset_name.casefold() in line.casefold():
                        return filepath
                    else:
                        break
    return None

def get_datasets(basefolder: str, arff: bool, csv: bool, dat: bool, max_num: int = None) -> list[Dataset]:
    # datasets_filenames = ['ailerons.arff','bank-full.arff','cardiography_new.arff','contraceptive.arff','cpu_act.arff',
    #  'delta_elevators.arff','diabetes.arff','german_credit.arff','ionosphere.arff','mammography.arff',
    #  'page-blocks_new.arff', 'puma8NH.arff','puma32H.arff','seismic-bumps.arff','space_ga.arff','wind.arff']

    min_number_of_rows = 500
    loader = Loader()
    randomSeed = 42
    datasets: dict[str, Dataset] = {}
    directory = Path(basefolder)
    for filepath in directory.iterdir():
        if arff and filepath.name.endswith('.arff'):
            dataset = loader.readArff(filepath.as_posix(), randomSeed, None, None, 0.66)
        elif csv and filepath.name.endswith('.csv'):
            dataset = loader.readCsv(filepath.as_posix(), randomSeed, 0.66)
        elif dat and filepath.name.endswith('.dat'):
            dataset = loader.readDat(filepath.as_posix(), randomSeed, 0.66)
        else:
            continue

        if not _is_valid_dataset(dataset):
            continue
        if dataset.name in datasets:
            filename = filepath.name
            dataset.name = filename.split('.')[0]
            if dataset.name in datasets:
                raise Exception(f'Dataset {dataset.name} already exists')
        datasets[dataset.name] = dataset

        if max_num is not None and len(datasets) >= max_num:
            break

    datasets_list = list(datasets.values())
    Logger.Info(f'Loaded only datasets with at least {min_number_of_rows} rows and less than 21 features: ' +
                ', '.join(dataset.name for dataset in datasets_list))
    return datasets_list

#region Load datasets filepath from a file
def get_datasets_from_file(filepath: str) -> list[Dataset]:
    """Read dataset paths from a file and return the loaded datasets."""
    datasets = []
    with open(filepath, 'r') as f:
        paths = [line.strip() for line in f.readlines() if line.strip()]

    for path in paths:
        if not os.path.exists(path):
            print(f'Could not find dataset {path}')
            continue
        dataset = get_dataset(path)
        if dataset is not None:
            datasets.append(dataset)
    return datasets

def get_value_from_argument(flag_name: str, raise_error_if_not_exists: bool, help_description: str = '') -> Optional[str]:
    """
    :param flag_name: flag name, e.g. '--datasets-file'
    :param raise_error_if_not_exists:
    :param help_description: help description for the flag, e.g. 'Path to file containing dataset paths (one per line)'
    :return: the value of the flag or None if it doesn't exist.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(flag_name, type=str, help=help_description)
    args, unknown_args = parser.parse_known_args()

    flag_attr_name = flag_name.strip('-').replace('-', '_')

    flag_value = getattr(args, flag_attr_name, None)
    if flag_value is None:
        if raise_error_if_not_exists:
            raise ValueError(f"Argument '{flag_name}' not found")
        return None

    return flag_value


def _get_datasets_from_file_by_argument(flag_name: str, raise_error_if_not_exists: bool) -> Optional[list[Dataset]]:
    """
    :return: list of datasets, loaded from the dataset file if provided in arguments.
    """
    filepath = get_value_from_argument(flag_name, raise_error_if_not_exists, 'Path to file containing dataset paths (one per line)')
    if not os.path.exists(filepath):
        if raise_error_if_not_exists:
            raise ValueError(f"File not found for argument '{flag_name}'")
        return None

    datasets = get_datasets_from_file(filepath)
    if datasets and len(datasets) > 0:
        Logger.Info(f'Loaded datasets from file: {filepath}: ' +
                    ', '.join([dataset.name for dataset in datasets]))
        return datasets

    elif raise_error_if_not_exists:
        raise ValueError(f"No datasets were loaded in path: {filepath}. Please check the input paths.")

    return None


def get_test_datasets_from_arg(raise_error_if_not_exists: bool) -> Optional[list[Dataset]]:
    """
    :return: list of datasets, loaded from the dataset file if provided in arguments.
    """
    return _get_datasets_from_file_by_argument('--datasets-test-file', raise_error_if_not_exists)

def get_train_datasets_from_arg(raise_error_if_not_exists: bool) -> Optional[list[Dataset]]:
    """
    :return: list of datasets, loaded from the dataset file if provided in arguments.
    """
    return _get_datasets_from_file_by_argument('--datasets-file', raise_error_if_not_exists)
#endregion