import os
import argparse
import random
from pathlib import Path

# Import dataset_folders from the main_rl module
from RL.config import dataset_folders
from RL.DatasetUtils import get_dataset
from RL.DatasetUtils import get_datasets

def collect_dataset_filepaths(dataset_folders_list):
    """Collect all dataset filepaths from the provided folders."""
    all_filepaths = []
    valid_filepaths = {}

    for folder in dataset_folders_list:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"Warning: Folder {folder} does not exist.")
            continue

        for filepath in folder_path.glob('*'):
            if filepath.suffix.lower() in ('.arff', '.csv', '.dat'):
                all_filepaths.append(str(filepath.as_posix()))

    # Filter for successfully loading datasets
    for filepath in all_filepaths:
        dataset = get_dataset(filepath)
        if dataset is None:
            print(f"Skipping dataset {filepath} because it is invalid")
        elif dataset.name in valid_filepaths:
            print(f"Skipping dataset {filepath} because it already exists")
        else:
            valid_filepaths[dataset.name] = filepath

    print(f"Filtered out {len(all_filepaths) - len(valid_filepaths)} invalid datasets")
    return list(valid_filepaths.values())

def generate_kfolds(filepaths, k=5, seed=42):
    """Generate k-fold splits from the list of filepaths."""
    random.seed(seed)
    # Create a copy to avoid modifying the original list
    shuffled_paths = filepaths.copy()
    random.shuffle(shuffled_paths)

    # Calculate fold size
    fold_size = len(shuffled_paths) // k
    # Handle remainder
    remainder = len(shuffled_paths) % k

    fold_splits = []
    start_idx = 0

    for i in range(k):
        # Add one extra item to some folds if we have remainder
        extra = 1 if i < remainder else 0
        fold_end = start_idx + fold_size + extra
        test_fold = shuffled_paths[start_idx:fold_end]
        train_fold = shuffled_paths[:start_idx] + shuffled_paths[fold_end:]
        fold_splits.append((train_fold, test_fold))
        start_idx = fold_end

    return fold_splits

def write_folds_to_files(fold_splits, output_dir: str):
    """Write train and test folds to separate files."""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    for i, (train_fold, test_fold) in enumerate(fold_splits):
        train_file = os.path.join(output_dir, f"fold_{i + 1}_train.txt")
        test_file = os.path.join(output_dir, f"fold_{i + 1}_test.txt")

        with open(train_file, 'w') as f:
            for filepath in train_fold:
                f.write(f"{filepath}\n")
        print(f"Wrote {len(train_fold)} training dataset paths to {train_file}")

        with open(test_file, 'w') as f:
            for filepath in test_fold:
                f.write(f"{filepath}\n")
        print(f"Wrote {len(test_fold)} testing dataset paths to {test_file}")

def main():
    num_of_folds = 4
    seed = 42
    output_dir = "scripts/kfolds/xx_datasets" # datasets paths are relative to RL folder

    print(f"Collecting dataset filepaths from: {dataset_folders}")
    filepaths = collect_dataset_filepaths(dataset_folders)
    print(f"Found {len(filepaths)} dataset files")

    if not filepaths:
        print("Error: No dataset files found. Please check the dataset folders.")
        return

    fold_splits = generate_kfolds(filepaths, k=num_of_folds, seed=seed)
    write_folds_to_files(fold_splits, output_dir=output_dir)

    print(f"\nK-fold dataset splits successfully generated!")
    print(f"Each test fold contains approximately {len(filepaths) // num_of_folds} dataset files")
    print(f"Each train fold contains approximately {len(filepaths) - (len(filepaths) // num_of_folds)} dataset files")
    print(f"Fold files are stored in the '{output_dir}' directory")

if __name__ == "__main__":
    main()
