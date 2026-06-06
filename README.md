# INFER (INductive Feature Engineering via Reinforcement)

Run commands from the `RL/` directory unless noted otherwise.

# INFER training guide:
This project implements a reinforcement learning approach using inner and outer agents for feature selection and classification tasks.

## Running the Program
To run the program, use the following command format:
```bash
python main_rl.py --datasets-file <train_datasets_file> 
  --datasets-test-file <test_datasets_file> 
  --outer-agent-weights <outer_weights_path> 
  --inner-agent-weights <inner_weights_path> 
  --classifier <classifier_name>
  --checkpoint_folder <checkpoint_folder_path>
```

### Command Parameters:
- `--datasets-file`: Path to the file containing the list of training datasets (required)
- `--datasets-test-file`: Path to the file containing the list of test datasets (required)
- `--outer-agent-model-type`: Outer Env Agent's model type [DQN, PPO] (required)
- `--outer-agent-weights`: Path to the pre-trained outer agent weights file (optional)
- `--inner-agent-weights`: Path to the pre-trained inner agent weights file (optional)
- `--classifier`: Type of classifier to use for evaluation. Options include `RandomForest`, `DecisionTree`, and `XGBoost` (required)
- `--checkpoint_folder`: Path to the folder containing checkpoint files to resume training from (optional)

### Example:
```bash
python main_rl.py --datasets-file scripts/kfolds/fold_1_train.txt --datasets-test-file scripts/kfolds/fold_1_test.txt --outer-agent-weights runs/log_20250619_kvr6dipz/DQN_StableOuterAgent_cuda_kvr6dipz_weights.pth --inner-agent-weights runs/log_20250619_kvr6dipz/DRQN_InnerAgent_cuda_kvr6dipz_weights.pth --classifier RandomForest
```

### Example with checkpoint resume:
`python main_rl.py --datasets-file scripts/kfolds/fold_1_train.txt --datasets-test-file scripts/kfolds/fold_1_test.txt --classifier RandomForest --checkpoint_folder runs/log_20250619_kvr6dipz`

## Program Behavior
The program will:
1. Load the specified training and test datasets
2. Initialize inner and outer agents (loading pre-trained weights if specified, or resume from checkpoint if specified)
3. Train the agents for 100 rounds (or until convergence)
4. Evaluate performance every 2 training rounds
5. Save model weights and logs in the `runs` directory

If a checkpoint folder is specified, the program will resume training from the saved checkpoint state instead of starting fresh.

## Output
All logs and model weights are stored in the `runs` directory, organized by run date and ID.

## Evaluation
Evaluation runs inference on test datasets, selects the best generated feature columns, and compares results against benchmark papers (OpenFE, MAFESE, LLMFE).

All inference artifacts live under `scripts/inferences/log_<date>_<id>/` (PKL files with generated columns under `fold_*_train/full_weight/`).

Run all commands from the `RL/` directory.

### Evaluation steps

**1. Run inference** — `scripts/EvaluateModel.py` runs trained agents on test data and writes PKL logs with generated columns under `scripts/inferences/log_<date>_<id>/`.

Two mutually exclusive setups (do not mix both in one run):

*Explicit weights and test datasets* — one inference folder (`NO_FOLD_NAME/`):

```bash
python scripts/EvaluateModel.py \
  --datasets-test-file <test_dataset_file> \
  --outer-agent-weights <outer-weights-path> \
  --inner-agent-weights <inner-weights-path> \
  --classifier <classifier_name>
```

*K-fold training runs via regex* — one subfolder per matched `runs/log_*` fold (weights, classifier, and test list read from each run’s `program_info.txt`; optional first argument is stored in `experiment_note.txt`):

```bash
python scripts/EvaluateModel.py "<evaluation description>" \
  --log-folders-regex "runs/log_20250625*"
```

**2. Select best columns** — `scripts/SelectBestColumns.py` reads `fold_*_train/full_weight/*.pkl` and writes `selected_columns_<Classifier>_<OuterAgent>.xlsx` (e.g. `selected_columns_XGBoost_PPO.xlsx`) in each matched inference folder (one sheet per strategy plus `Comparison`).

```bash
python scripts/SelectBestColumns.py \
  --log_folder_parent_path_regex "scripts/inferences/log_20260318_*"
```

Optional parallelism (defaults to CPU count if omitted):

```bash
python scripts/SelectBestColumns.py \
  --log_folder_parent_path_regex "scripts/inferences/log_20260318_*" \
  --num_workers 8
```

**3. Compare selected columns to a benchmark paper** — `scripts/CompareSelectedColumnsToBenchmark.py` compares all strategy sheets from `selected_columns_*.xlsx` against OpenFE, MAFESE, or LLMFE, appends an `AggregatedComparison` sheet, and can optionally write a per-dataset summary. Run once per benchmark CSV. `--model` (`xgb` / `rf`) and `--benchmark_prefix` can be omitted when auto-detection works.

Writes `compare_selected_vs_<prefix>_<model>.xlsx` next to the input (e.g. `compare_selected_vs_mafese_xgb.xlsx`).

```bash
python scripts/CompareSelectedColumnsToBenchmark.py \
  --excel_path scripts/inferences/log_<date>_<id>/selected_columns_XGBoost_PPO.xlsx \
  --benchmark_csv other_work/mafese/mafese_benchmark_results.csv
```

Other benchmark CSVs: `other_work/openfe/openfe_benchmark_results.csv`, `other_work/llmfe/llmfe_benchmark_results.csv`.

*Per-dataset summary* — also writes `summary_<model>_<prefix>.xlsx` (Strategy3/4/5, MeanOfStrategies, and paper AUC per dataset):

```bash
python scripts/CompareSelectedColumnsToBenchmark.py \
  --excel_path scripts/inferences/log_<date>_<id>/selected_columns_XGBoost_PPO.xlsx \
  --benchmark_csv other_work/mafese/mafese_benchmark_results.csv \
  --summary
```

## Installation

Python 3.14 free-threaded (`3.14t`) with [uv](https://docs.astral.sh/uv/). Run from `RL/` (Slurm default venv: `.venv314t`). Do not use repo-root `requirements.txt`.

1. `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Restart your shell (or `source` your profile)
3. `cd RL`
4. `uv python install 3.14t`
5. `uv venv --python 3.14t .venv314t`
6. `source .venv314t/bin/activate`
7. GPU: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
8. CPU: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
9. `uv pip install pandas stable-baselines3 scikit-learn xgboost openpyxl liac-arff gymnasium scipy matplotlib msgpack-numpy`
10. Optional: `uv pip install openml`