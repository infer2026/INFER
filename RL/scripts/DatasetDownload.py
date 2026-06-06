import glob
import os
import shutil
from io import open
from os.path import join
from pathlib import Path
from Evaluation.Classifiers.Classifier import calculate_score
from Properties import Properties
from Utils.Loader import Loader
from Utils.Parallel import parallel_foreach_threaded
# !pip install openml

import openml
from openml import datasets, tasks, runs, flows, config, study
from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd
import numpy as np

from Data.Dataset import Dataset
from RL.DatasetUtils import get_dataset, get_arff_dataset_name_by_attribute
from RL.config import dataset_folders
from RL.scripts.ScriptUtils import get_baseline_AUC_score
from Operators.Operator import Operator, outputType

# DOWNLOAD_DIR = '../ML_Background/Datasets/openml'
# DOWNLOAD_DIR = '../ML_Background/Datasets/NotFromEK'
DOWNLOAD_DIR = '../ML_Background/Datasets/NotFromEK2'
# DOWNLOAD_DIR = '../ML_Background/Datasets/openml_more'
# DOWNLOAD_DIR = '../ML_Background/Datasets/EK'
ABOVE_90_AUC_DOWNLOAD_DIR = '../ML_Background/Datasets/above_90_auc'
MIN_ROWS = 500
MIN_FEATURES = 20
MAX_FEATURES = 60


def _check_arff_file(filepath) -> (bool, str):
    """ check if arff file is valid, i.e. does not contain any string attributes and has at least 50k rows"""
    if not filepath.endswith(".arff"):
        return (True, "not arff")
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        row_count = 0
        col_count = 0
        data_section = False
        for line in lines:
            line = line.strip().lower()
            if line.startswith('@attribute'):
                col_count += 1
                continue
            if line.startswith('@data'):
                data_section = True
                continue
            if not data_section and col_count > MAX_FEATURES + 1:
                return (False, f"has more than {MAX_FEATURES} attributes")
            if data_section:
                if line and not line.startswith('%'):
                    row_count += 1
                    if row_count > 50_000:
                        return (False, "more than 50k rows")
    return (True, '')

def _reduce_dataset_features(dataset: Dataset, target_num_of_features = 20) -> Dataset:
    """
    Reduce the number of features by finding redundant ones.
    Uses VarianceThreshold to remove low-variance features, then SelectKBest to narrow to MAX_FEATURES.
    """
    # Get current number of features (excluding target)
    feature_columns = dataset.getAllColumnsName(False) #[col for col in dataset.df.columns if col != dataset.targetClass]
    current_num_features = len(feature_columns)
    
    # Early exit if we already have the desired number of columns or fewer
    if current_num_features <= target_num_of_features:
        print(f"Dataset already has {current_num_features} features (<= {MAX_FEATURES}), no reduction needed")
        return dataset
    
    print(f"Reducing features from {current_num_features} to {target_num_of_features}")
    
    # Separate features and target
    X = dataset.df[feature_columns]
    y = dataset.df[dataset.targetClass]
    
    # Step 1: Remove low-variance features using VarianceThreshold
    # Only apply to numeric columns
    numeric_cols = dataset.getAllNumericColumnsName(False) # X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = dataset.getAllDiscreteColumnsName(False) #[col for col in feature_columns if col not in numeric_cols]
    assert len(numeric_cols) + len(categorical_cols) == len(feature_columns), \
        f"numeric_cols and categorical_cols should sum to total cols for dataset {dataset.name}"
    # Track selected columns from step to step
    selected_columns = []
    
    if len(numeric_cols) > 0:
        X_numeric = X[numeric_cols]
        
        # Calculate variance for each numeric column
        variances = X_numeric.var()
        
        # Identify low-variance columns (variance < 0.1) as candidates for removal
        low_variance_threshold = 0.1
        low_variance_cols = variances[variances < low_variance_threshold].index.tolist()
        
        # Calculate how many columns we need to remove to reach target
        current_total = len(numeric_cols) + len(categorical_cols)
        columns_to_remove = current_total - target_num_of_features
        
        if columns_to_remove > 0 and len(low_variance_cols) > 0:
            # Sort low-variance columns by variance (ascending - lowest first)
            low_variance_cols_sorted = variances[low_variance_cols].sort_values(ascending=True).index.tolist()
            
            # Remove only as many low-variance columns as needed (up to available low-variance cols)
            num_to_remove = min(columns_to_remove, len(low_variance_cols_sorted))
            cols_to_remove = set(low_variance_cols_sorted[:num_to_remove])
            
            # Keep all numeric cols except the ones being removed
            kept_numeric_cols = [col for col in numeric_cols if col not in cols_to_remove]
            selected_columns.extend(kept_numeric_cols)
            print(f"Removed {num_to_remove} lowest-variance numeric columns (variance < {low_variance_threshold})")
        else:
            # No need to remove any columns via variance, or no low-variance columns exist
            selected_columns.extend(numeric_cols)
    else:
        pass  # No numeric columns to process
    
    # Add all categorical columns
    selected_columns.extend(categorical_cols)
    
    print(f"After variance-based removal: {len(selected_columns)} features remaining")
    
    # Step 2: Use SelectKBest to narrow down to MAX_FEATURES if still needed
    if len(selected_columns) > target_num_of_features:
        # For SelectKBest, we need numeric features
        # Use only the selected columns from step 1
        X_for_selection = X[selected_columns]
        
        # Apply SelectKBest
        selector = SelectKBest(score_func=f_classif, k=target_num_of_features)
        selector.fit(X_for_selection, y)
        
        # Get the selected feature names
        selected_columns = [selected_columns[i] for i in range(len(selected_columns)) if selector.get_support()[i]]
    
    print(f"After SelectKBest: {len(selected_columns)} features remaining")
    
    # Only now create the final reduced dataframe with selected columns + target
    final_columns = selected_columns + [dataset.targetClass]
    reduced_df = dataset.df[final_columns].copy()
    
    # Create new Dataset object with reduced features
    # Keep the same folds, target, name, seed, and other properties
    reduced_dataset = Dataset(
        df=reduced_df,
        folds=dataset.folds,
        targetClass=dataset.targetClass,
        name=dataset.name,
        seed=dataset.randomSeed,
        maxNumOfValsPerDiscreteAttribtue=dataset.maxNumOfDiscreteValuesForInstancesObject
    )
    
    return reduced_dataset

def filter_good_datasets(source_dir):
    destination_dir = source_dir.rstrip('/') + '_filtered'
    if not os.path.exists(destination_dir):
        os.makedirs(destination_dir)

    Properties.classifier = "RandomForest"
    
    # collect existing datasets names to avoid duplicates from openml
    existing_datasets_names = set()
    for dataset_folder in dataset_folders:
        dataset_folder = Path(dataset_folder)
        for filepath in dataset_folder.glob('*'):
            if filepath.name.split('.')[-1] not in ['arff', 'csv', 'dat']: continue
            ds_name = filepath.name.split('.')[0]
            existing_datasets_names.add(ds_name)
            if filepath.name.endswith('.arff'):
                ds_name = get_arff_dataset_name_by_attribute(filepath)
                if ds_name is not None:
                    existing_datasets_names.add(ds_name)

    for filename in os.listdir(source_dir):
        print("-" * 100)
        src_filepath = os.path.join(source_dir, filename)
        destination_filepath = os.path.join(destination_dir, filename)

        if not filename.endswith(('.arff', '.csv', '.dat')) or os.path.exists(destination_filepath):
            print(f"Skipping dataset {filename} because it is not a valid dataset or already exists")
            continue

        (valid, err_msg) = _check_arff_file(src_filepath)
        if not valid:
            print(f"Skipping dataset {filename}. reason: {err_msg}")
            continue
        if filename.split('.')[0] in existing_datasets_names:
            continue

        try:
            dataset = get_dataset(src_filepath)
            if dataset is None:
                print(f"Skipping dataset {filename}")
                continue
            reduced_dataset = _reduce_dataset_features(dataset)            
            if (reduced_dataset.df.shape[0] < MIN_ROWS) or not (4 <= reduced_dataset.df.shape[1] <= MAX_FEATURES + 1):
                print(f"Skipping dataset {filename} because it is too small {reduced_dataset.df.shape[0]} or has too many features {reduced_dataset.df.shape[1]}")
                continue
            if reduced_dataset.name in existing_datasets_names:
                print(f"Skipping dataset {filename} because it already exists in other dataset")
                continue
            
            # Check if at least one column is numerical (not all categorical)
            feature_columns = [col for col in reduced_dataset.df.columns if col != reduced_dataset.targetClass]
            has_numerical = any(Operator.getSeriesType(dataset.df[col]) == outputType.Numeric for col in feature_columns)
            if not has_numerical:
                print(f"Skipping dataset {filename} because all columns are categorical")
                continue
            
            # Check baseline AUC
            baseline_auc = calculate_score(reduced_dataset)
            if baseline_auc >= 0.9:
                print(f"Skipping dataset {filename} because baseline AUC is too high: {baseline_auc:.3f}")
                continue
            
            if dataset.df.shape[1] == reduced_dataset.df.shape[1]:
                shutil.copy2(src_filepath, destination_filepath)
                print(f"Copied dataset {filename}")
            else:
                loader = Loader()
                loader.save_arff2(destination_filepath, reduced_dataset.df, reduced_dataset.name)
                print(f"Copied dataset {filename} (reduced)")
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

def create_and_copy_above_90_auc_datasets():
    """Create and copy datasets with baseline AUC >= 0.9 from raw (non-filtered) folders to ABOVE_90_AUC_DOWNLOAD_DIR."""
    destination_dir = ABOVE_90_AUC_DOWNLOAD_DIR
    os.makedirs(destination_dir, exist_ok=True)
    Properties.classifier = "RandomForest"

    raw_dirs = list(dict.fromkeys(
        [f.removesuffix('_filtered') for f in (Path(d).as_posix() for d in dataset_folders)]
        + [str(Path(dataset_folders[0]).parent)]
    ))

    for source_dir in raw_dirs:
        if not os.path.isdir(source_dir):
            continue
        for filename in os.listdir(source_dir):
            src_filepath = os.path.join(source_dir, filename)
            destination_filepath = os.path.join(destination_dir, filename)

            if not filename.endswith(('.arff', '.csv', '.dat')) or os.path.exists(destination_filepath):
                continue
            (valid, _) = _check_arff_file(src_filepath)
            if not valid:
                continue

            try:
                dataset = get_dataset(src_filepath)
                if dataset is None:
                    continue
                reduced_dataset = _reduce_dataset_features(dataset)
                if (reduced_dataset.df.shape[0] < MIN_ROWS) or not (4 <= reduced_dataset.df.shape[1] <= MAX_FEATURES + 1):
                    continue

                feature_columns = [col for col in reduced_dataset.df.columns if col != reduced_dataset.targetClass]
                if not any(Operator.getSeriesType(dataset.df[col]) == outputType.Numeric for col in feature_columns):
                    continue

                baseline_auc = calculate_score(reduced_dataset)
                if baseline_auc < 0.9:
                    continue

                if dataset.df.shape[1] == reduced_dataset.df.shape[1]:
                    shutil.copy2(src_filepath, destination_filepath)
                else:
                    Loader().save_arff2(destination_filepath, reduced_dataset.df, reduced_dataset.name)
                print(f"Copied {filename} (AUC={baseline_auc:.3f})")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

    filtered_dirs = [d for d in dataset_folders if str(d).endswith('_filtered')]
    conflicts = []
    for filename in os.listdir(destination_dir):
        if not filename.endswith(('.arff', '.csv', '.dat')):
            continue
        for filtered_dir in filtered_dirs:
            if os.path.exists(os.path.join(filtered_dir, filename)):
                conflicts.append((filename, filtered_dir))
    assert not conflicts, (
        "Copied above-90-AUC files must not exist in filtered dataset folders: "
        + ", ".join(f"{name} in {folder}" for name, folder in conflicts)
    )

def delete_bad_datasets():
    keywords = ['forex', 'seed', 'credit']
    for filename in os.listdir(DOWNLOAD_DIR):
        if not filename.endswith(('.arff', '.csv', '.dat')):
            continue
        filepath = os.path.join(DOWNLOAD_DIR, filename)
        if any(keyword in filename.lower() for keyword in keywords):
            try:
                os.remove(filepath)
                print(f"Deleted {filename}")
            except Exception as e:
                print(f"Error deleting {filename}: {str(e)}")

def download_dataset(row_data):
    try:
        did, name = row_data
        dataset = openml.datasets.get_dataset(did, download_data=True)
        # if len(dataset.features) > 20 + 1:
        #     print(f"Skipping dataset {name} (ID: {did}) because it has too many features")
        #     return
        destination_filepath = os.path.join(DOWNLOAD_DIR, name + '.arff')
        if os.path.exists(destination_filepath):
            print(f"Skipping dataset {name} (ID: {did}) because it already exists")
            return
        shutil.copy2(dataset.data_file, destination_filepath)
        print(f"Downloaded dataset {name} (ID: {did})")
    except Exception as e:
        print(f"Error downloading dataset {name}: {str(e)}")

def download_all_datasets():
    # config.apikey = 'YOUR_KEY'
    # config.server = 'https://www.openml.org/api/v1'
    # config.set_cache_directory(os.path.expanduser(download_dir))
    # config.cachedir = download_dir
    config.connection_n_retries = 0

    # Get list of all datasets
    # suit_ids = [271, 293, 454]
    # # dataset_ids = set()
    # for suit_id in suit_ids:
    #     suit = openml.study.get_suite(suite_id=suit_id)
    #     dataset_ids.update(suit.data)
    # datasets = openml.datasets.list_datasets(data_id=dataset_ids, output_format='dataframe')
    datasets = openml.datasets.list_datasets(output_format='dataframe')

    # Filter for binary classification datasets with >500 instances
    # Exclude datasets with keywords from delete_bad_datasets function
    bad_keywords = ['forex', 'seed', 'credit']
    datasets = datasets[
        (datasets['NumberOfInstances'] > 500) &
        (datasets['NumberOfInstances'] < 50_000) &
        (datasets['NumberOfClasses'] == 2) &
        # (datasets['NumberOfFeatures'] < 20 + 1) & 
        ((MIN_FEATURES < datasets['NumberOfFeatures']) & (datasets['NumberOfFeatures'] < MAX_FEATURES)) & # find bigger datasets that we'll renove columns later
        (~datasets['name'].str.lower().str.contains('|'.join(bad_keywords), na=False))
        ]

    # Prepare dataset information for parallel processing
    dataset_info = list(zip(datasets['did'], datasets['name']))
    dataset_info = [(info, ) for info in dataset_info]
    # Download datasets in parallel
    # with mp.Pool(processes=mp.cpu_count()-1) as pool:
    #     pool.map(download_dataset, dataset_info)
    os.environ['OPENML_SKIP_PARQUET'] = 'true'
    parallel_foreach_threaded(download_dataset, dataset_info)
    # for info in dataset_info:
    #     download_dataset(info)

    print('Done')

def test_arff_after_filter():
    source_dir = DOWNLOAD_DIR
    destination_dir = source_dir.rstrip('/') + '_filtered'
    
    for filename in os.listdir(destination_dir):
        print("-" * 100)
        src_filepath = os.path.join(source_dir, filename)
        destination_filepath = os.path.join(destination_dir, filename)

        if not filename.endswith(('.arff', '.csv', '.dat')):
            print(f"Skipping dataset {filename} because it is not a valid dataset")
            continue

        (valid, err_msg) = _check_arff_file(src_filepath)
        if not valid:
            print(f"Skipping dataset {filename}. reason: {err_msg}")
            continue

        try:
            pre_dataset = get_dataset(src_filepath)
            post_dataset = get_dataset(destination_filepath)
    
            if pre_dataset.df.shape == post_dataset.df.shape:
                print(f"dataset {pre_dataset.name} shapes are the same: {pre_dataset.df.shape}")
                continue
            
            post_cols = post_dataset.df.columns.tolist()
            pre_cols = pre_dataset.df[post_cols].columns.tolist()

            if pre_dataset.df[pre_cols].equals(post_dataset.df[post_cols]):
                print(f"dataset {pre_dataset.name} columns are the same")
                continue
            
            print(f"The dataframe columns are different: {pre_cols} -> {post_cols}")
            
        except Exception as e:
            print(f"Error processing {filename}: {str(e)}")

if __name__ == '__main__':
    '''
    This script is used to download datasets from OpenML and filter them for further training.
    The steps are: 1. Download datasets, 2. Delete bad datasets, 3. Filter good datasets (and below 90% AUC) to other folder, 4. Test the arff file after filter.
    '''
    # step 1: Downlad datasets
    #  download_all_datasets()
    # step 2: Delete bad datasets
    # delete_bad_datasets()
    # step 3: Filter good datasets to other folder
    # filter_good_datasets(DOWNLOAD_DIR)
    # test_arff_after_filter()


    '''
    This script is used to create and copy datasets with baseline AUC >= 0.9 from raw (non-filtered) folders to ABOVE_90_AUC_DOWNLOAD_DIR.
    '''
    create_and_copy_above_90_auc_datasets()