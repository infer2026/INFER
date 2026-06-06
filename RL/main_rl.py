import os
import sys
import time
from datetime import datetime

from Properties import Properties
# import cProfile
# import pstats

from RL.AgentUtils import get_latest_trained_models, save_global_checkpoint, global_checkpoint, \
    get_new_log_folder_name, append_text_to_file, configure_classifier_n_jobs, compile_rl_modules
from RL.DatasetUtils import get_train_datasets_from_arg, get_test_datasets_from_arg, get_value_from_argument
from RL.Evaluator import Evaluator
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Stable.StableOuterEnvAgent import StableOuterEnvAgent
from RL.config import dataset_based_features_folder_path
from RL.logs.ExploreKitEnvLogger import EKStreamLogger, NoOpLogger, StdoutLogger
from RL.scripts.ScriptUtils import format_program_args

checkpoint_filename = 'checkpoint.json'


def main():
    
    logs_folder_name = get_value_from_argument('--checkpoint-folder', False,
                                               "Folder path to load checkpoint from and keep training on")
    if logs_folder_name is None or len(logs_folder_name) == 0:
        # Get parent experiment folder from environment variable
        parent_folder = os.environ.get('JOB_ID_ENV', '')
        # Create log folder with timestamp and random guid
        log_folder = get_new_log_folder_name()
        
        if parent_folder:
            # If parent folder is specified, nest the log folder inside it
            logs_folder_name = os.path.join(parent_folder, log_folder)
        else:
            # Otherwise, just use the log folder directly
            logs_folder_name = log_folder    
        logs_folder_filepath = os.path.join('runs', logs_folder_name)
        outer_agent_weights, inner_agent_weights = None, None
        print(f"No checkpoint folder specified, creating new log folder: {logs_folder_filepath}")
    else:
        logs_folder_filepath = logs_folder_name
        outer_agent_weights, inner_agent_weights = get_latest_trained_models(logs_folder_filepath, include_cpu=True, include_gpu=True)
        print(f"Loading checkpoint from: {logs_folder_filepath} with weights: {outer_agent_weights} and {inner_agent_weights}")

    info_file_path = os.path.join(logs_folder_filepath, 'program_info.txt')

    datasets = get_train_datasets_from_arg(raise_error_if_not_exists=True)
    test_datasets = get_test_datasets_from_arg(raise_error_if_not_exists=True)

    outer_agent_weights = outer_agent_weights if outer_agent_weights is not None else get_value_from_argument('--outer-agent-weights', False, "Outer Env Agent's weights filepath")
    inner_agent_weights = inner_agent_weights if inner_agent_weights is not None else get_value_from_argument('--inner-agent-weights', False, "Inner Env Agent's weights filepath")
    Properties.classifier = get_value_from_argument('--classifier', True,
                                                    "Classifier to use for evaluation [RandomForest,DecisionTree,XGBoost]")
    outer_agent_model_type = get_value_from_argument('--outer-agent-model-type', True, "Outer Env Agent's model type [DQN, PPO]")
    configure_classifier_n_jobs()
    print(f'Using classifier={Properties.classifier}, classifierNJobs={Properties.classifierNJobs}')
    dataset_based_feature_cache = DatasetBasedFeatureCache(datasets + test_datasets, dataset_based_features_folder_path)
    print('Using datasets: ' + ', '.join(dataset.name for dataset in datasets))
    append_text_to_file(f'program got arguments:\n{format_program_args()}', info_file_path)
    append_text_to_file(f'Start time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', info_file_path)

    innerEnvAgent = InnerEnvWrapper(datasets, dataset_based_feature_cache, logs_folder_filepath, NoOpLogger(logs_folder_filepath, 'inner'),
                                    optional_model_parameters_filepath=inner_agent_weights)
    outer_env_agent = StableOuterEnvAgent(innerEnvAgent, datasets, dataset_based_feature_cache, logs_folder_filepath,
                                          NoOpLogger(logs_folder_filepath, 'outer'),NoOpLogger(logs_folder_filepath, 'auc'),
                                          optional_model_parameters_filepath=outer_agent_weights)

    # compile DRQN / outer policy modules (falls back to eager on failure)
    # compile_rl_modules(innerEnvAgent, outer_env_agent, outer_agent_model_type)

    
    outer_env_agent.train(1) # we want to know in advance for potentials issues

    # train Inner Env Agent
    start = time.time()

    innerEnvAgent.train(innerEnvAgent.episodes)
    
    inner_agent_delta = time.time() - start
    print('Inner Env Agent training summary: {} seconds'.format(inner_agent_delta))

    # train Outer Env Agent
    start = time.time()
    outer_env_agent.train(outer_env_agent.episodes)
    outer_agent_delta = time.time() - start
    print('Outer Env Agent training summary: {} seconds'.format(outer_agent_delta))


    outer_env_agent.close()
    innerEnvAgent.close()

    save_global_checkpoint(global_checkpoint(finished=True, logs_folder=logs_folder_name), os.path.join(logs_folder_filepath, checkpoint_filename))
    print('Finished')
    append_text_to_file(f'End time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', info_file_path)

if __name__ == '__main__':
    main()