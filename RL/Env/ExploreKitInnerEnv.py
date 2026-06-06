import random
from collections import OrderedDict
from enum import auto, IntFlag
from functools import cache
from typing import List, Dict, Optional, Any, Hashable, NamedTuple, Union, Tuple

import numpy as np
import pandas as pd

from Data.Dataset import Dataset
from Data.Fold import Fold
from Evaluation.AttributeInfo import AttributeInfo
# from Evaluation.Classifiers.DTClassifier import DTClassifier
# from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from Evaluation.OperatorAssignment import OperatorAssignment
from Evaluation.OperatorAssignmentBasedAttributes import OperatorAssignmentBasedAttributes
from Evaluation.OperatorsAssignmentsManager import OperatorsAssignmentsManager
from Operators.Operator import Operator, outputType
from Properties import Properties
from RL.Env.Environment import Environment, ActionResult
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Env.FeaturesCache.DatasetScoreCache import DatasetScoreCache, ScoreMetrics
from RL.Env.RewardShaping import TerminalRewardShaper
from RL.scripts.StatsFromLog import plot_success_count_from_logfile2
from RL.logs.ExploreKitEnvLogger import BaseLogger
from RL.config import RL_CACHE_MAX_ENTRIES_PER_DATASET
from Utils.Logger import Logger
from Utils.Serializer import Serializer

Action = int

MAX_PARENTBASE_ENTRIES_PER_DATASET = RL_CACHE_MAX_ENTRIES_PER_DATASET
MAX_INBETWEEN_ENTRIES_PER_DATASET = RL_CACHE_MAX_ENTRIES_PER_DATASET

# {dataset_name: OrderedDict[feature_name, feature_attrs]}
MultiDatasetParentBaseFeatureCache = dict[str, OrderedDict[Hashable, list]]
# {dataset_name: OrderedDict[(feature_name, inbetween_index), inbetween_feature_attrs]}
MultiDatasetInbetweenFeatureCache = dict[str, OrderedDict[Tuple[Hashable, Hashable], list]]


def _trim_ordered_dict(cache: OrderedDict, max_entries: int) -> None:
    while len(cache) > max_entries:
        cache.popitem(last=False)


def _load_parentbase_features_cache(raw: dict) -> MultiDatasetParentBaseFeatureCache:
    if not raw:
        return {}
    out: MultiDatasetParentBaseFeatureCache = {}
    for dataset_name, per_dataset in raw.items():
        cache = OrderedDict(per_dataset)
        _trim_ordered_dict(cache, MAX_PARENTBASE_ENTRIES_PER_DATASET)
        out[dataset_name] = cache
    return out


def _load_inbetween_features_cache(raw: dict) -> MultiDatasetInbetweenFeatureCache:
    if not raw:
        return {}
    out: MultiDatasetInbetweenFeatureCache = {}
    for dataset_name, per_dataset in raw.items():
        flat: OrderedDict[Tuple[Hashable, Hashable], list] = OrderedDict()
        sample_key = next(iter(per_dataset.keys()), None)
        if sample_key is not None and isinstance(sample_key, tuple):
            flat = OrderedDict(per_dataset)
        else:
            for feature_name, indices in per_dataset.items():
                for index, attributes_values in indices.items():
                    flat[(feature_name, index)] = attributes_values
        _trim_ordered_dict(flat, MAX_INBETWEEN_ENTRIES_PER_DATASET)
        out[dataset_name] = flat
    return out

DatasetWithIndexAndSelectedCols = NamedTuple(
    "DatasetWithIndexAndSelectedCols",
    [('selected_columns',list[str]), ('dataset', Dataset), ('extra_features',  Union[list[str], None])]
)

IMPROVE_SCORE = 5.0
VALID_SCORE = 1.0
NO_SCORE = 0.0
INVALID_SCORE = -1.0
# BAD_SCORE = -10.0

class AvailableActions(IntFlag):
    EMPTY = 0
    NUMERIC_FEATURE = auto()
    DISCRETE_FEATURE = auto()
    UNARY_ACTIONS = auto()
    BINARY_ACTIONS = auto()
    GROUPBY_ACTIONS = auto()
    FINISH_ACTION = auto()
    ALL_AVAILABLE = (NUMERIC_FEATURE | DISCRETE_FEATURE | UNARY_ACTIONS |
                     BINARY_ACTIONS | GROUPBY_ACTIONS | FINISH_ACTION)
    ANY_FEATURE = NUMERIC_FEATURE | DISCRETE_FEATURE
    ANY_ACTION = UNARY_ACTIONS | BINARY_ACTIONS | GROUPBY_ACTIONS

class ExploreKitInnerEnv(Environment):

    MAX_EPISODE_LEN = 10
    NUM_OF_FEATURES = 4
    def __init__(self, datasets: list[Dataset], logger: BaseLogger,
                 parentbase_feature_cache_filepath: str, inbetween_feature_cache_filepath: str,
                 dataset_based_feature_cache: DatasetBasedFeatureCache, dataset_scores_cache: DatasetScoreCache,
                 reward_shaper: TerminalRewardShaper = None):
        self.reward_shaper = reward_shaper if reward_shaper is not None else TerminalRewardShaper()
        self.parentbase_feature_cache_filepath = parentbase_feature_cache_filepath
        self.inbetween_feature_cache_filepath = inbetween_feature_cache_filepath

        self.datasets: dict[str, Dataset] = {dataset.name: dataset for dataset in datasets}
        self.datasets_names = list(self.datasets.keys())
        self.global_epoch = 0

        self.dataset_based_features_cache = dataset_based_feature_cache

        self.current_dataset: Optional[Dataset] = None
        self.features: Optional[List[pd.Series]] = None
        self.unary_operators = OperatorsAssignmentsManager.getUnaryOperatorsList()
        self.binary_operators = OperatorsAssignmentsManager.getBinaryOperatorsList()
        self.groupby_operators = OperatorsAssignmentsManager.getGroupByOperatorsList()
        self.actions_space = (1 + self.NUM_OF_FEATURES + len(self.unary_operators) +
                              len(self.binary_operators) + len(self.groupby_operators))
        self.numeric_features_idx: Optional[np.ndarray] = None
        self.discrete_features_idx: Optional[np.ndarray] = None
        (exists, res) = Serializer.binary_deserialize(parentbase_feature_cache_filepath)
        self.parentbase_features_cache: MultiDatasetParentBaseFeatureCache = (
            _load_parentbase_features_cache(res) if exists else {}
        )
        (exists, res) = Serializer.binary_deserialize(inbetween_feature_cache_filepath)
        self.inbetween_features_cache: MultiDatasetInbetweenFeatureCache = (
            _load_inbetween_features_cache(res) if exists else {}
        )
        self.state: Optional[np.ndarray] = None
        self.selected_features: List[pd.Series] = []
        self.selected_features_indices = np.zeros(shape=(self.NUM_OF_FEATURES,), dtype=np.int_)
        self.feat_to_index: Optional[Dict[Any, int]] = None
        self.is_valid_ending = False
        self.is_improving_ending = False
        self.last_improve_delta = 0.0
        self.last_reward = 0
        self.step_count = 1
        self.prev_action: Action = -1

        # classifier
        self.dataset_score_cache = dataset_scores_cache
        # self.classifier_name = classifier_name
        # self.baseline_score: dict[str, float] = { dataset.name: self._get_score(dataset, dataset.df) for dataset in datasets }

        self.logger = logger
        self.reset()  # set observation size

    def reset(self, selected_dataset_and_columns: DatasetWithIndexAndSelectedCols = None):
        if selected_dataset_and_columns is None:
            self._use_round_robin_sampling = True
            dataset = self.datasets[
                self.datasets_names[self.global_epoch % len(self.datasets_names)]
            ]
            discrete_columns = dataset.getAllColumnsOfType(pd.api.types.is_integer_dtype, False)
            numeric_columns = dataset.getAllColumnsOfType(pd.api.types.is_float_dtype, False)
            #TODO: check that does not harm existing logic
            min_discrete_col_count = max(0, self.NUM_OF_FEATURES - len(numeric_columns))
            max_discrete_col_count = min(3, len(discrete_columns))
            discrete_columns_to_choose = random.randint(min_discrete_col_count, max_discrete_col_count)
            features: List[pd.Series] = random.sample(discrete_columns, discrete_columns_to_choose)
            features.extend(random.sample(numeric_columns, self.NUM_OF_FEATURES - discrete_columns_to_choose))
            extra_features = None
        else:
            self._use_round_robin_sampling = False
            selected_columns = selected_dataset_and_columns.selected_columns
            dataset = selected_dataset_and_columns.dataset
            extra_features = selected_dataset_and_columns.extra_features
            features = [col for _, col in dataset.df[selected_columns].items()]

        self.current_dataset = dataset
        self.features = features
        self.numeric_features_idx = (
            np.array([col_type == outputType.Numeric for col_type in Operator.get_series_list_types(features)], dtype=np.int_))
        self.discrete_features_idx = 1 - self.numeric_features_idx
        self.selected_features = []
        self.feat_to_index = {f.name:i for i,f in enumerate(features)}
        self.selected_features_indices[:] = 0
        self.is_valid_ending = False
        self.is_improving_ending = False
        self.last_improve_delta = 0.0
        self.last_baseline_metrics: Optional[ScoreMetrics] = None
        self.last_new_metrics: Optional[ScoreMetrics] = None
        self.last_reward = NO_SCORE
        self.step_count = 1
        self.prev_action = -1

        parent_based_features = self._get_parentbase_features(dataset.name, features)
        inbetween_base_features = self._get_inbetween_base_features(dataset, features)
        # available_actions_features = self._convert_available_actions_to_feature(self._get_available_actions(False))
        available_actions_features = self.get_available_actions_vector()
        prev_action_feature = self._get_prev_action_feature()
        self.state = np.concatenate([self.dataset_based_features_cache.get_attributes(dataset, extra_features),
                                     parent_based_features,
                                     inbetween_base_features, available_actions_features, prev_action_feature])

        self.logger.end_line()

        return self.state

    def sample(self) -> ActionResult:
        random_action = np.random.randint(self.actions_space)
        return self.step(random_action)

    def get_action_space(self) -> int:
        """return number of actions exists"""
        return self.actions_space

    def get_observation_space(self) -> int:
        """return size of observation (state) space"""
        return self.state.shape[0]

    def step(self, action: Action) -> ActionResult:
        if self.step_count == 1:
            self.logger.write_to_line([self.current_dataset.name])

        selected_action, op_idx = self.map_action_to_available_actions(action)
        if selected_action in AvailableActions.ANY_FEATURE:
            if self.features[op_idx].name in map(lambda f: f.name, self.selected_features):
            # if self.selected_features_indices[action] == 1:
                action_result = ActionResult(new_state=self.state, reward=INVALID_SCORE, done=True, partially_done=True)
            else:
                self.selected_features.append(self.features[action])
                self.selected_features_indices[action] = 1
                action_result = ActionResult(new_state=self.state, reward=NO_SCORE, done=False, partially_done=False)
            if Operator.getSeriesType(self.features[op_idx]) == outputType.Numeric:
                action_desc = f'F_NUM_{self.features[op_idx].name}'
            elif Operator.getSeriesType(self.features[op_idx]) == outputType.Discrete:
                action_desc = f'F_DIS_{self.features[op_idx].name}'
            else:
                raise Exception('Not supported column type')
            self.is_valid_ending = False
            self.logger.write_to_line([action_desc])

        elif selected_action in AvailableActions.ANY_ACTION:
            if selected_action in AvailableActions.UNARY_ACTIONS: op_dict = self.unary_operators
            elif selected_action in AvailableActions.BINARY_ACTIONS: op_dict = self.binary_operators
            elif selected_action in AvailableActions.GROUPBY_ACTIONS: op_dict = self.groupby_operators
            else: raise Exception('Unexpected enum')

            op = op_dict[op_idx]
            action_result = self._action_of_operation(op)
            self.selected_features_indices[:] = 0

            if self.is_improving_ending:
                self.logger.write_to_line([op.getName(), self.selected_features[0].name,
                                           'improve ' + str(self.last_improve_delta), action_result.reward])
            else:
                self.logger.write_to_line([op.getName(), self.selected_features[0].name,
                                           'valid', action_result.reward])

        elif selected_action in AvailableActions.FINISH_ACTION:
            action_desc = 'Done'
            if self.is_valid_ending:
                if self.is_improving_ending:
                    action_result = ActionResult(new_state=self.state, reward=self.last_reward + IMPROVE_SCORE, done=True, partially_done=True)
                else:
                    action_result = ActionResult(new_state=self.state, reward=VALID_SCORE, done=True, partially_done=True)
            else:
                action_result = ActionResult(new_state=self.state, reward=INVALID_SCORE, done=True, partially_done=True)

            self.logger.write_to_line([action_desc, action_result.reward])
        else:
            raise Exception("action is out of range")

        self._rebuild_state(action_result.done)
        self.prev_action = action
        self.step_count += 1
        self.last_reward = action_result.reward
        # if (self.step_count == self.MAX_EPISODE_LEN) and (not action_result.done):
        #     action_result = ActionResult(action_result.new_state, -1, True)

        if action_result.done:
            if self._use_round_robin_sampling:
                self.global_epoch += 1
            self.logger.end_line()
            # action_result = ActionResult(new_state=action_result.new_state,
            #                              reward=action_result.reward,
            #                              done=True, partially_done=action_result.partially_done)
            # return action_result
        elif action_result.partially_done:
            self.logger.end_line_partially()

        return action_result
        # return ActionResult(new_state=action_result.new_state, reward=NO_SCORE, done=False, partially_done=False)

    def checkpoint(self):
        # Temporarily skip dataset/parent/value serialization; keep only checkpoint and weights.
        # fut1 = Serializer.binary_serialize_async(self.parentbase_feature_cache_filepath, self.parentbase_features_cache)
        # fut2 = Serializer.binary_serialize_async(self.inbetween_feature_cache_filepath, self.inbetween_features_cache)
        # fut3 = self.dataset_score_cache.save_cache_async()
        # fut1.result()
        # fut2.result()
        # fut3.result()
        pass

    def close(self):
        log_filepath = self.logger.finish_log()
        self.checkpoint()

        if log_filepath:
            plot_success_count_from_logfile2(log_filepath, folder_to_save=self.logger.save_folder)

    # region Action
    def _action_of_operation(self, op: Operator) -> ActionResult:
        assert len(self.selected_features) != 0, 'Should be valid'

        if len(self.selected_features) >= 2:
            source_columns = self.selected_features[:-1]
            target_columns = [self.selected_features[-1]]
        else:
            source_columns = self.selected_features
            target_columns = []

        assert op.isApplicable(self.current_dataset, source_columns, target_columns), 'Should be applicable'

        self.is_valid_ending = True

        op.processTrainingSet(self.current_dataset, source_columns, target_columns)
        new_feature = op.generate(self.current_dataset, source_columns, target_columns)
        #TODO: Fix later
        if (new_feature.abs() > 1e+5).any():
            # Logger.Warn("The feature of dataset: {}, contains very large values! feature name: {}"
            #             .format(self.current_dataset.name,new_feature.name))
            return ActionResult(new_state=self.state, reward=INVALID_SCORE, done=True, partially_done=True)
        if not np.isfinite(new_feature).all():
            Logger.Warn("The feature of dataset: {}, contains nan or inf! feature name: {}"
                        .format(self.current_dataset.name,new_feature.name))
            return ActionResult(new_state=self.state, reward=INVALID_SCORE, done=True, partially_done=True)

        require_full = self.reward_shaper.requires_full_metrics
        baseline_metrics = self.dataset_score_cache.get_score_metrics(
            self.current_dataset, self.current_dataset.df,
            self.current_dataset.getAdditionalFeatures(), require_full=require_full)
        self.selected_features.clear()
        self.selected_features.append(new_feature)
        self.feat_to_index[new_feature.name] = len(self.feat_to_index)+1

        df = self.current_dataset.df.copy()
        df.insert(0, 'new_feature', new_feature)    # last col is labels
        new_metrics = self.dataset_score_cache.get_score_metrics(
            self.current_dataset, df,
            self.current_dataset.getAdditionalFeatures() + [new_feature.name], require_full=require_full)

        self.last_baseline_metrics = baseline_metrics
        self.last_new_metrics = new_metrics

        if self.reward_shaper.is_improving(baseline_metrics, new_metrics):
            self.is_improving_ending = True
            # Legacy semantics: only refresh the delta on improvement.
            self.last_improve_delta = new_metrics.auc - baseline_metrics.auc
            return ActionResult(new_state=self.state, reward=IMPROVE_SCORE, done=False, partially_done=True)
        else:
            self.is_improving_ending = False
            return ActionResult(new_state=self.state, reward=NO_SCORE, done=False, partially_done=True)
    # except Exception as ex:
    #     Logger.Error("Got new feature with infinite value. Dataset:{}, feature: {}"
    #                  .format(self.current_dataset.name, new_feature), ex)
    #     return ActionResult(new_state=self.state, reward=NO_SCORE, done=True, partially_done=True)

    def _remove_star_from_series_name(self, column: pd.Series):
        while (str(column.name)[-1] == '*') and (str(column.name)[:-1] in self.current_dataset.df.columns):
            column = column.rename(str(column.name)[:-1])
        return column
    # endregion

    # region BuildState
    def _get_parentbase_features(self, dataset_name: str, features: List[pd.Series]):
        oaba = OperatorAssignmentBasedAttributes()
        empty_oa = OperatorAssignment([], [], Operator(), None)
        parentbase_features = []
        dataset_cache = self.parentbase_features_cache.setdefault(dataset_name, OrderedDict())
        for feature in features:
            if feature.name in dataset_cache:
                dataset_cache.move_to_end(feature.name)
                attributes_values = dataset_cache[feature.name]
            else:
                attributes_infos = oaba.getGeneratedAttributeValuesMetaFeatures(self.datasets[dataset_name], empty_oa, feature)
                self._add_is_discrete_to_feature(attributes_infos, feature)
                attributes_values = [attr.value for attr in attributes_infos.values()]
                while len(dataset_cache) >= MAX_PARENTBASE_ENTRIES_PER_DATASET:
                    dataset_cache.popitem(last=False)
                dataset_cache[feature.name] = attributes_values
            parentbase_features.append(attributes_values)
        return np.concatenate(parentbase_features)

    def _add_is_discrete_to_feature(self, attr_info: Dict[int, AttributeInfo], col: pd.Series):
        attr_info[len(attr_info)] = AttributeInfo("isOutputDiscrete", outputType.Discrete,
                                                  1 if pd.api.types.is_integer_dtype(col) else 0,
                                                  2)

    def _get_inbetween_base_features(self, dataset: Dataset, features: List[pd.Series]):
        names = [f.name for f in features]
        oaba = OperatorAssignmentBasedAttributes()
        empty_oa = OperatorAssignment([], [], Operator(), None)
        inbetween_features = []
        dataset_cache = self.inbetween_features_cache.setdefault(dataset.name, OrderedDict())
        for i, feature in enumerate(features):
            index = tuple(sorted(names[:i] + names[i + 1:]))
            cache_key = (feature.name, index)
            if cache_key in dataset_cache:
                dataset_cache.move_to_end(cache_key)
                attributes_values = dataset_cache[cache_key]
            else:
                df = pd.concat(features, axis=1)
                dataset_replica = dataset.replicateDataset()
                dataset_replica.df = df
                attributes_infos = oaba.getGeneratedAttributeValuesMetaFeatures(dataset, empty_oa, feature)
                attributes_values = [attr.value for attr in attributes_infos.values()]
                while len(dataset_cache) >= MAX_INBETWEEN_ENTRIES_PER_DATASET:
                    dataset_cache.popitem(last=False)
                dataset_cache[cache_key] = attributes_values
            inbetween_features.append(attributes_values)
        return np.concatenate(inbetween_features)

    @cache
    def map_action_to_available_actions(self, action: Action) -> (AvailableActions, int):
        """ :returns AvailableActions and index of action or feature in this group of actions/features"""
        num_of_features = len(self.features)
        if action < num_of_features:
            return (AvailableActions.DISCRETE_FEATURE | AvailableActions.NUMERIC_FEATURE, action)

        elif action < num_of_features + len(self.unary_operators):
            op_idx = action - num_of_features
            return (AvailableActions.UNARY_ACTIONS, op_idx)

        elif action < num_of_features + len(self.unary_operators) + len(self.binary_operators):
            op_idx = action - len(self.unary_operators) - num_of_features
            return (AvailableActions.BINARY_ACTIONS, op_idx)

        elif action < num_of_features + len(self.unary_operators) + len(self.binary_operators) + len(self.groupby_operators):
            op_idx = action - len(self.unary_operators) - len(self.binary_operators) - num_of_features
            return (AvailableActions.GROUPBY_ACTIONS, op_idx)

        elif action == self.actions_space - 1:
            return (AvailableActions.FINISH_ACTION, 0)

        else:
            raise Exception("action is out of range")

    def get_available_actions_vector(self) -> np.ndarray:
        available_actions = self.get_available_actions()
        return self.get_vector_from_available_actions(available_actions)

    def get_available_actions(self) -> AvailableActions:
        """ :returns a feature (one-hot vector) that describes the available actions
            - if no feature has selected -> can select any feature (numeric/discrete)
            - if new feature created -> continue to create new features or finish
            - if one numeric column has selected -> can select numeric column or unary operator or finish
            - if one discrete column have selected -> can select discrete column or numeric column or finish
            - if two numeric columns have selected -> can select binary operator
            - if discrete + numeric columns have selected -> can select GroupBy operator
            - if two discrete columns have selected -> can select numeric column
            - if two discrete + numeric columns have selected -> can select GroupBy operator"""
        if self.step_count == self.MAX_EPISODE_LEN:
            return AvailableActions.FINISH_ACTION

        n_selected = len(self.selected_features)

        if n_selected == 0:
            return AvailableActions.DISCRETE_FEATURE | AvailableActions.NUMERIC_FEATURE

        if n_selected == 1:
            can_finish_flag = AvailableActions.FINISH_ACTION if self.step_count > 2 else AvailableActions.EMPTY
            series_type = Operator.getSeriesType(self.selected_features[0])

            if series_type  == outputType.Numeric:
                return AvailableActions.NUMERIC_FEATURE | AvailableActions.UNARY_ACTIONS | can_finish_flag
            elif series_type == outputType.Discrete:
                return AvailableActions.DISCRETE_FEATURE | AvailableActions.NUMERIC_FEATURE | can_finish_flag
            else:
                raise Exception('Column is neither discrete or numeric')

        if n_selected == 2:
            column_types = Operator.get_series_list_types(self.selected_features)
            if column_types == [outputType.Numeric, outputType.Numeric]:
                return AvailableActions.BINARY_ACTIONS
            elif column_types == [outputType.Discrete, outputType.Discrete]:
                return AvailableActions.NUMERIC_FEATURE
            elif column_types == [outputType.Discrete, outputType.Numeric]:
                return AvailableActions.GROUPBY_ACTIONS
            else:
                raise Exception('Got unexpected columns combination: ' + ', '.join(map(str, column_types)))

        if n_selected == 3:
            column_types = Operator.get_series_list_types(self.selected_features)
            if column_types == [outputType.Discrete,    outputType.Discrete, outputType.Numeric]:
                return AvailableActions.GROUPBY_ACTIONS

        raise Exception('Unexpected to reach here, column types: ' +
                        ', '.join(map(str,Operator.get_series_list_types(self.selected_features))))

    def get_vector_from_available_actions(self, available_actions: AvailableActions) -> np.ndarray:
        v = np.zeros(self.actions_space)

        num_of_features = len(self.features)
        count = num_of_features

        if AvailableActions.DISCRETE_FEATURE in available_actions:
            v[:count] = self.discrete_features_idx
        if AvailableActions.NUMERIC_FEATURE in available_actions:
            v[:count] += self.numeric_features_idx
        v[:count] *= (1 - self.selected_features_indices)  # one-hot of selected features

        if AvailableActions.UNARY_ACTIONS in available_actions:
            start_index = num_of_features
            count = len(self.unary_operators)
            v[start_index:start_index + count] = 1

        if AvailableActions.BINARY_ACTIONS in available_actions:
            start_index = num_of_features + len(self.unary_operators)
            count = len(self.binary_operators)
            v[start_index:start_index + count] = 1

        if AvailableActions.GROUPBY_ACTIONS in available_actions:
            start_index = num_of_features + len(self.unary_operators) + len(self.binary_operators)
            count = len(self.groupby_operators)
            v[start_index:start_index + count] = 1

        if AvailableActions.FINISH_ACTION in available_actions:
            start_index = num_of_features + len(self.unary_operators) + len(self.binary_operators) + len(self.groupby_operators)
            count = 1
            v[start_index:start_index + count] = 1
        return v

    def _get_prev_action_feature(self) -> np.ndarray:
        feature = np.zeros((self.actions_space))
        if self.prev_action == -1:
            return feature
        feature[self.prev_action] = 1
        return feature

    def _rebuild_state(self, done: bool):
        # available_actions = self._get_available_actions(done)
        # available_actions_features = self._convert_available_actions_to_feature(available_actions)
        available_actions_features = self.get_available_actions_vector()
        prev_action_feature = self._get_prev_action_feature()
        self.state[- available_actions_features.shape[0] - prev_action_feature.shape[0]:
                   - prev_action_feature.shape[0]] = available_actions_features
        self.state[- prev_action_feature.shape[0]:] = prev_action_feature

    # endregion
