import os
from os.path import join
import time
import multiprocessing as mp

import numpy as np

from Data.Dataset import Dataset
from Properties import Properties
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Env.FeaturesCache.DatasetScoreCache import DatasetScoreCache
from RL.InnerEnvAgent import InnerEnvWrapper
# from RL.Stable.StableOuterEnvAgent import StableOuterEnvAgent
from RL.logs.ExploreKitEnvLogger import EKLazyLogger, EKStreamLogger
from RL.scripts.CompareEvaluation import get_latest_files, parse_file_with_stats
from RL.scripts.Stats import relative_reduction_error


def _run_evaluation_worker(inner_agent_class, outer_agent_class,
                           datasets: list[Dataset], dataset_based_feature_cache: DatasetBasedFeatureCache,
                           evaluator_log_folder_path: str, outer_model_parameters: dict,
                           experiments, run_counter: int, classifier: str,
                           inner_q_state_dict: dict, inner_q_target_state_dict: dict,
                           use_full_random: bool = False):
    try:
        Properties.classifier = classifier
        # Create a unique run folder in the child process to avoid logger/file handler forking issues
        run_folder = join(evaluator_log_folder_path, f'run_{run_counter}')
        os.makedirs(run_folder, exist_ok=True)

        # Create fresh loggers in the child process only
        inner_logger = EKStreamLogger(run_folder, 'inner')
        outer_logger = EKStreamLogger(run_folder, 'outer')
        auc_logger = EKStreamLogger(run_folder, 'auc')

        # Reconstruct agents in the child process
        inner_agent = inner_agent_class(datasets, dataset_based_feature_cache, run_folder, inner_logger)

        # If provided, load the inner agent weights/state from training agent
        try:
            if inner_q_state_dict is not None:
                inner_agent.Q.load_state_dict(inner_q_state_dict)
            if inner_q_target_state_dict is not None:
                inner_agent.Q_target.load_state_dict(inner_q_target_state_dict)
        except Exception:
            pass

        outer_agent = outer_agent_class(inner_agent, datasets, dataset_based_feature_cache, run_folder, outer_logger, auc_logger)

        # Load model parameters and run inference
        outer_agent.model.set_parameters(outer_model_parameters)
        outer_agent.inference(experiments, use_full_random=use_full_random)

        # Close loggers so files are flushed and renamed with end time
        inner_logger.finish_log()
        outer_logger.finish_log()
        auc_logger.finish_log()
    except Exception as ex:
        # Best effort: print to stderr; avoid crashing the parent
        try:
            import traceback, sys
            print('Evaluator worker failed:', ex, file=sys.stderr)
            traceback.print_exc()
        except Exception:
            pass


class Evaluator:
    def __init__(self, outer_agent, inner_agent, datasets: list[Dataset], log_folder_path:str,
                 dataset_based_feature_cache: DatasetBasedFeatureCache):
        self._datasets = datasets
        self._dataset_based_feature_cache = dataset_based_feature_cache
        self.dataset_score_cache = DatasetScoreCache("scripts/inferences/", datasets)
        self.evaluator_run_count = 0
        self.evaluator_log_folder_path = join(log_folder_path, 'evaluator')

        # save training agents for their updated weights
        self._training_outer_agent = outer_agent
        self._training_inner_agent = inner_agent

        # Do NOT create loggers in the parent process to avoid forking file handlers
        self._inner_env_logger: EKStreamLogger = None
        self._outer_env_logger: EKStreamLogger = None
        self._auc_logger: EKStreamLogger = None

        # Store agent classes for reconstruction in the child process
        self._inner_agent_class = type(inner_agent)
        self._outer_agent_class = type(outer_agent)

        # stats (kept for compatibility; not updated in async evaluation here)
        self.best_stats = {dataset.name: {'mean': float('-inf'), 'max': float('-inf'), 'dataset': dataset}
                           for dataset in datasets}
        self.lastest_rre_mean_improvements = [0.0]
        self.lastest_rre_max_improvements = [0.0]

    def evaluate(self) -> bool:
        # Spawn a new process to run evaluation asynchronously (PyTorch-safe via 'spawn')
        ctx = mp.get_context('spawn')
        outer_params = self._training_outer_agent.model.get_parameters()
        # Try to capture inner agent weights if available
        try:
            inner_q_sd = getattr(self._training_inner_agent, 'Q').state_dict()
            inner_q_target_sd = getattr(self._training_inner_agent, 'Q_target').state_dict()
        except Exception:
            inner_q_sd = None
            inner_q_target_sd = None
        p = ctx.Process(target=_run_evaluation_worker, kwargs= {
            'inner_agent_class': self._inner_agent_class,
            'outer_agent_class': self._outer_agent_class,
            'datasets': self._datasets,
            'dataset_based_feature_cache': self._dataset_based_feature_cache,
            'evaluator_log_folder_path': self.evaluator_log_folder_path,
            'outer_model_parameters': outer_params,
            'experiments': 5,
            'run_counter': self.evaluator_run_count,
            'classifier': Properties.classifier,
            'inner_q_state_dict': inner_q_sd,
            'inner_q_target_state_dict': inner_q_target_sd,
            'use_full_random': False
        })
        p.daemon = False
        p.start()
        # Do not join; return immediately per requirement
        return False

    def _reset_loggers(self):
        """
        By finishing using finish_log(), the log files are flushed and closed.
        So we can read them and start new log files in the next inference runs.
        :return:
        """
        if self._inner_env_logger is not None:
            self._inner_env_logger.finish_log()
        if self._outer_env_logger is not None:
            self._outer_env_logger.finish_log()
        if self._auc_logger is not None:
            self._auc_logger.finish_log()

        self._increment_run_count()

    def _increment_run_count(self):
        """
        Create a new folder for the next run and set the log folder path for the new loggers.
        :return:
        """
        self.evaluator_run_count += 1
        new_evaluator_log_folder_path = join(self.evaluator_log_folder_path, f'run_{self.evaluator_run_count}')
        os.makedirs(new_evaluator_log_folder_path, exist_ok=True)

        # Avoid creating loggers in the parent process; they will be created in child
        # self._inner_env_logger = EKStreamLogger(new_evaluator_log_folder_path, 'inner')
        # self._outer_env_logger = EKStreamLogger(new_evaluator_log_folder_path, 'outer')
        # self._auc_logger = EKStreamLogger(new_evaluator_log_folder_path, 'auc')
        # self._inner_env_logger.save_folder = new_evaluator_log_folder_path
        # self._outer_env_logger.save_folder = new_evaluator_log_folder_path
        # self._auc_logger.save_folder = new_evaluator_log_folder_path