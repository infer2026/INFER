# Run train on all folds, with all model setups

FOLD_FILE_PATH_PATTERN="scripts/kfolds/82_datasets/fold_%d_train.txt"
TEST_FILE_PATH_PATTERN="scripts/kfolds/82_datasets/fold_%d_test.txt"

# Get current date in YYYYMMDD format
CURRENT_DATE=$(date +%Y%m%d)

# Function to run training for a specific classifier and model type
# Usage: run_training <TYPE> <CLASSIFIER>
run_training() {
    local TYPE=$1
    local CLASSIFIER=$2
    
    local NOTE="$TYPE, train inner and then outer, inner reward no multiply by steps, No accumulated reward, $CLASSIFIER classifier"
    local PARENT_FOLDER="exp_${CURRENT_DATE}_${CLASSIFIER}_${TYPE}"
    
    export SBATCH_OUTPUT=runs/$PARENT_FOLDER/job-%J.out
    export JOB_ID_ENV=$PARENT_FOLDER
    mkdir -p runs/$PARENT_FOLDER

    for fold in {1..4}; do
        fold_file_path=$(printf $FOLD_FILE_PATH_PATTERN $fold)
        test_file_path=$(printf $TEST_FILE_PATH_PATTERN $fold)
        
        job_id=$(sbatch scripts/ekpy_job_cpu main_rl.py "$NOTE" --datasets-file $fold_file_path --datasets-test-file $test_file_path --classifier $CLASSIFIER --outer-agent-model-type $TYPE | awk '{print $4}')
        echo "$TYPE & $CLASSIFIER (fold $fold) job id: $job_id, parent folder: $PARENT_FOLDER"
    done
}

# Run all combinations
# run_training "DQN" "XGBoost"
# run_training "DQN" "RandomForest"
# run_training "PPO" "XGBoost"
run_training "PPO" "RandomForest"

# Resume training from checkpoint for an existing exp folder.
# For each inner log_* folder that has no .png (not finished), parses program_info.txt
# for datasets and runs training with --checkpoint-folder.
# Usage: run_training_from_checkpoint <exp_folder>
#   exp_folder: e.g. runs/exp_20260311_XGBoost_PPO or exp_20260311_XGBoost_PPO
run_training_from_checkpoint() {
    local EXP_FOLDER=$1
    if [[ -z "$EXP_FOLDER" ]]; then
        echo "Usage: run_training_from_checkpoint <exp_folder>"
        return 1
    fi
    if [[ "$EXP_FOLDER" != runs/* ]]; then
        EXP_FOLDER="runs/$EXP_FOLDER"
    fi
    if [[ ! -d "$EXP_FOLDER" ]]; then
        echo "Error: $EXP_FOLDER is not a directory"
        return 1
    fi

    for log_dir in "$EXP_FOLDER"/log_*/; do
        [[ -e "$log_dir" ]] || continue
        # Skip if any png file exists (finished)
        if compgen -G "${log_dir}*.png" > /dev/null 2>&1; then
            echo "Skipping $log_dir (has png, finished)"
            continue
        fi
        local program_info="${log_dir}program_info.txt"
        if [[ ! -f "$program_info" ]]; then
            echo "Skipping $log_dir (no program_info.txt)"
            continue
        fi
        # Parse program_info.txt: NOTE is first line after "program got arguments:"
        local NOTE=$(awk '/program got arguments:/ { getline; gsub(/^[ \t]+|[ \t]+$/, ""); print; exit }' "$program_info")
        # Use -- so grep treats patterns as patterns, not options
        local DATASETS_FILE=$(grep -m1 -- '--datasets-file ' "$program_info" | sed 's/.*--datasets-file //')
        local DATASETS_TEST_FILE=$(grep -m1 -- '--datasets-test-file ' "$program_info" | sed 's/.*--datasets-test-file //')
        local CLASSIFIER=$(grep -m1 -- '--classifier ' "$program_info" | sed 's/.*--classifier //')
        local MODEL_TYPE=$(grep -m1 -- '--outer-agent-model-type ' "$program_info" | sed 's/.*--outer-agent-model-type //')

        if [[ -z "$DATASETS_FILE" || -z "$DATASETS_TEST_FILE" ]]; then
            echo "Skipping $log_dir (missing datasets-file or datasets-test-file in program_info.txt)"
            continue
        fi
        [[ -z "$NOTE" ]] && NOTE="Resume training, $CLASSIFIER classifier, $MODEL_TYPE"

        export SBATCH_OUTPUT="${log_dir%/}/job-%J.out"
        local checkpoint_path="${log_dir%/}/"
        job_id=$(sbatch scripts/ekpy_job main_rl.py "$NOTE" --datasets-file "$DATASETS_FILE" --datasets-test-file "$DATASETS_TEST_FILE" --classifier "$CLASSIFIER" --outer-agent-model-type "$MODEL_TYPE" --checkpoint-folder "$checkpoint_path" | awk '{print $4}')
        echo "Resume $log_dir (classifier=$CLASSIFIER, type=$MODEL_TYPE) job id: $job_id"
    done
}


# Resume incomplete runs from an existing exp folder (no .png in log_* = not finished):
# run_training_from_checkpoint runs/exp_20260311_XGBoost_PPO

# Evaluate model: for each subfolder of an experiment, run EvaluateModel.py with
# --log-folders-regex set to that subfolder path (so one log folder per job).
# Usage: evaluate_model <exp_folder>
#   exp_folder: e.g. runs/exp_20260311_XGBoost_PPO or exp_20260311_XGBoost_PPO
evaluate_model() {
    local EXP_FOLDER=$1
    if [[ -z "$EXP_FOLDER" ]]; then
        echo "Usage: evaluate_model <exp_folder>"
        return 1
    fi
    if [[ "$EXP_FOLDER" != runs/* ]]; then
        EXP_FOLDER="runs/$EXP_FOLDER"
    fi
    if [[ ! -d "$EXP_FOLDER" ]]; then
        echo "Error: $EXP_FOLDER is not a directory"
        return 1
    fi

    for log_dir in "$EXP_FOLDER"/*/; do
        [[ -e "$log_dir" ]] || continue
        [[ -d "$log_dir" ]] || continue
        # Skip if no .png (training not finished; EvaluateModel would skip anyway)
        if ! compgen -G "${log_dir}*.png" > /dev/null 2>&1; then
            echo "Skipping $log_dir (no .png, not finished)"
            continue
        fi
        local subfolder_name=$(basename "$log_dir")
        local log_folder_regex="${EXP_FOLDER}/${subfolder_name}"
        local NOTE="Evaluate model: $log_folder_regex"
        export SBATCH_OUTPUT="${EXP_FOLDER}/job-eval-%J.out"
        job_id=$(sbatch scripts/ekpy_job scripts/EvaluateModel.py "$NOTE" --log-folders-regex "$log_folder_regex" | awk '{print $4}')
        echo "Evaluate $log_folder_regex job id: $job_id"
    done
}
# evaluate_model runs/exp_20260311_XGBoost_PPO

# Analyze Evaluation
analyze_evaluation() {
    local NOTE="Analyze evaluation results"
    local BASE_FOLDER="scripts/inferences"
    local PARENT_FOLDER="$BASE_FOLDER/log_20260318_7z5w2yn8"
    
    export SBATCH_OUTPUT=$PARENT_FOLDER/job-cpu-%J.out

    job_id=$(sbatch scripts/ekpy_job_cpu scripts/CompareEvaluation.py "$NOTE" --log_folder_parent_path_regex $PARENT_FOLDER | awk '{print $4}')
    echo "$NOTE job id: $job_id, parent folder: $PARENT_FOLDER"
}
# analyze_evaluation
# job_id=$(sbatch scripts/ekpy_job_cpu scripts/CompareEvaluation.py "Print columns of inference" --log_folder_parent_path_regex scripts/inferences/log_202511*/ | awk '{print $4}')