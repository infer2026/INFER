# PKL Analysis with Incremental AUC Calculation

## Overview

This analysis script processes pickle files containing datasets with generated columns and calculates AUC scores incrementally as each generated column is added.

## Files Created/Modified

### New Files

1. **`RL/scripts/AnalyzePklAuc.py`** - Main analysis logic

    - `extract_dataset_name_from_filename()` - Extracts dataset name from pkl filename
    - `classify_column_types()` - Classifies columns as numeric/discrete using `Operator.getSeriesType`
    - `calculate_auc_for_columns()` - Calculates AUC using the classifier from Properties
    - `analyze_single_pkl_file()` - Analyzes a single pkl file with incremental AUC
    - `analyze_pkl_files_with_auc()` - Main function that processes all files and saves CSV

2. **`RL/scripts/test_pkl_analysis.py`** - Validation test script

### Modified Files

1. **`RL/scripts/CompareEvaluation.py`**
    - Added import for `analyze_pkl_files_with_auc`
    - Modified `collect_and_analyze_fold_pkl_files()` to:
        - Load classifier using `_set_classifier_from_parent_note()`
        - Call the new AUC analysis function
        - Save results to CSV in parent folder

## How It Works

### Column Identification

For each pickle file (e.g., `gen_monks-3_0.pkl`):

1. **Target column**: Last column in the dataframe
2. **Generated columns**: 5 columns before the target (indices -6 to -2)
3. **Original columns**: All columns before the generated ones

### AUC Calculation Process

1. Load the dataframe from pickle file
2. Create train/test split (80/20, stratified on target)
3. Calculate AUC progressively:
    - **Initial AUC**: Using only original columns
    - **AUC after gen 1**: Original + 1st generated column
    - **AUC after gen 2**: Original + 1st and 2nd generated columns
    - **AUC after gen 3**: Original + 1st, 2nd, and 3rd generated columns
    - **AUC after gen 4**: Original + 1st through 4th generated columns
    - **AUC after gen 5**: Original + all 5 generated columns

### Classifier

-   Uses `ClassifierFactory.create()` which respects `Properties.classifier`
-   Classifier is set from parent folder's `experiment_note.txt` file
-   Follows the same pattern as `DatasetScoreCache._get_score()`

## Output CSV Format

The analysis produces a CSV file with the following columns:

| Column                          | Type  | Description                              |
| ------------------------------- | ----- | ---------------------------------------- |
| `dataset_name`                  | str   | Dataset name extracted from filename     |
| `fold_name`                     | str   | Fold name (e.g., "fold_1_train")         |
| `pkl_file`                      | str   | Basename of the pickle file              |
| `num_rows`                      | int   | Number of rows in the dataset            |
| `num_original_columns`          | int   | Number of original columns               |
| `num_numeric_original_columns`  | int   | Number of numeric original columns       |
| `num_discrete_original_columns` | int   | Number of discrete original columns      |
| `initial_auc`                   | float | AUC with original columns only           |
| `auc_after_gen_1`               | float | AUC after adding 1st generated column    |
| `auc_after_gen_2`               | float | AUC after adding 2nd generated column    |
| `auc_after_gen_3`               | float | AUC after adding 3rd generated column    |
| `auc_after_gen_4`               | float | AUC after adding 4th generated column    |
| `auc_after_gen_5`               | float | AUC after adding all 5 generated columns |

## Usage

### Running the Analysis

```bash
cd /path/to/EKpy
python -m RL.scripts.CompareEvaluation --log_folder_parent_path_regex "RL/scripts/inferences/log_20250827_*"
```

Or in Python:

```python
from RL.scripts.CompareEvaluation import collect_and_analyze_fold_pkl_files

# Analyze a specific log folder
collect_and_analyze_fold_pkl_files('RL/scripts/inferences/log_20250827_uzitvyqc')

# Or use a glob pattern
collect_and_analyze_fold_pkl_files('RL/scripts/inferences/log_20250827_*')
```

### Direct Usage of AnalyzePklAuc

```python
from RL.scripts.AnalyzePklAuc import analyze_pkl_files_with_auc
from Properties import Properties

# Set the classifier
Properties.classifier = 'RandomForest'

# Prepare list of (file_path, fold_name) tuples
pkl_files = [
    ('/path/to/gen_dataset1_0.pkl', 'fold_1_train'),
    ('/path/to/gen_dataset2_0.pkl', 'fold_1_train'),
]

# Run analysis
results_df = analyze_pkl_files_with_auc(
    pkl_files,
    output_csv_path='output/analysis_results.csv'
)
```

## Output Location

CSV files are saved to the parent folder of the log directories with naming pattern:

```
pkl_auc_analysis_{log_folder_name}.csv
```

For example:

-   Input: `RL/scripts/inferences/log_20250827_uzitvyqc/fold_1_train/full_weight/*.pkl`
-   Output: `RL/scripts/inferences/pkl_auc_analysis_log_20250827_uzitvyqc.csv`

## Expected Folder Structure

```
RL/scripts/inferences/
└── log_20250827_uzitvyqc/
    ├── experiment_note.txt          # Contains classifier info
    ├── fold_1_train/
    │   ├── full_weight/
    │   │   ├── gen_dataset1_0.pkl
    │   │   ├── gen_dataset1_1.pkl
    │   │   └── ...
    │   └── random_walk/
    │       ├── gen_dataset1_0.pkl
    │       └── ...
    ├── fold_2_train/
    │   └── ...
    └── ...
```

## Implementation Details

### Column Type Classification

Uses `Operator.getSeriesType()` which classifies columns as:

-   **Numeric**: float dtypes
-   **Discrete**: int, categorical dtypes
-   **Date**: datetime dtypes (not counted in numeric/discrete)

### Train/Test Split

-   Split ratio: 80/20
-   Stratified on target variable
-   Random state: 42 (for reproducibility)

### Error Handling

-   Gracefully handles missing files
-   Reports errors per file without stopping analysis
-   Logs warnings for columns that can't be classified
-   Returns NaN for failed AUC calculations

## Testing

Run the validation test:

```bash
python RL/scripts/test_pkl_analysis.py
```

This will verify:

-   All imports work correctly
-   Dataset name extraction logic
-   Pickle file structure assumptions

## Notes

-   The analysis assumes exactly 5 generated columns per file
-   Files with fewer than 6 columns (5 generated + 1 target) will be skipped with a warning
-   All numeric results are rounded to 4 decimal places
-   The CSV file can be easily loaded into pandas for further analysis

## Troubleshooting

1. **"Could not set classifier from parent note"**

    - Ensure `experiment_note.txt` exists in the parent folder
    - Ensure it contains a line with `--classifier <classifier_name>`

2. **"Not enough columns in file"**

    - The file may not be a generated dataset file
    - Verify the file contains original + 5 generated + 1 target columns

3. **"Error calculating AUC"**
    - Check that the dataset has a valid binary target
    - Ensure the classifier is properly configured
    - Check for missing or invalid values in the data
