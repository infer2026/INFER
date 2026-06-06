import gymnasium as gym
# from gymnasium import spaces
from stable_baselines3.common.utils import spaces

import random
from collections import OrderedDict
from enum import auto, IntFlag
from typing import List, Dict, Optional, NamedTuple, Hashable

import numpy as np
import pandas as pd

from Data.Dataset import Dataset
from Data.Fold import Fold
from Evaluation.AttributeInfo import AttributeInfo
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from Evaluation.OperatorAssignment import OperatorAssignment
from Evaluation.OperatorAssignmentBasedAttributes import OperatorAssignmentBasedAttributes
from Operators.Operator import Operator, outputType
from Properties import Properties
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.Env.EnvCommonLogic import deserialize_binary_dict, add_value_based_features, value_based_features_path, \
    enriched_value_based_features_path, get_index_from_generated_features, trim_ordered_dict_lru
from RL.config import RL_CACHE_MAX_ENTRIES_PER_DATASET
from RL.Env.Environment import Environment, ActionResult
from RL.Env.ExploreKitInnerEnv import ExploreKitInnerEnv, DatasetWithIndexAndSelectedCols
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Stable.MaskableDiscrete import MaskableDiscrete
from RL.logs.ExploreKitEnvLogger import BaseLogger
from Utils.Serializer import Serializer

Action = int
# {dataset_name: {added_features_name: feature_attrs}}
MultiDatasetBasedFeatureCache = dict[str, dict[Hashable, list]]
# {dataset_name: {feature_name, {inbetween_features_names: inbetween_feature_attrs }}}
# MultiDatasetInbetweenFeatureCache = dict[str, dict[Hashable, dict[Hashable, list]]]

GOOD_FINISH_SCORE = 10.0
VALID_SCORE = 1.0
INVALID_SCORE = -1.0
NO_SCORE = 0.0
ADDITIONAL_SCORE_TO_INNER_ENV = 5.0
"""Adding a score so that the lowest score of inner env would be bigger than the highest score if the outer env.
This way reaching to the inner env would be noticeable."""

class AvailableActions(IntFlag):
    FEATURE_SELECTION = auto()
    UNARY_ACTIONS = auto()
    NON_UNARY_ACTIONS = auto()
    FINISH_ACTION = auto()
    ALL_AVAILABLE = FEATURE_SELECTION | UNARY_ACTIONS | NON_UNARY_ACTIONS | FINISH_ACTION

OuterEnvState = NamedTuple(
    "OuterEnvState",
    [('current_dataset_name',str), ('state', np.ndarray), ('selected_features', np.ndarray),
     ('selected_features_names', list[str]), ('columns_chosen_counter', int), ('prev_action', Action)]
)


# The outer environment should select 4 columns from the dataset.
# This 4 columns would be used by the inner env for best improvement of prediction
class ExploreKitOuterEnv(Environment, gym.Env):

    MAX_NUM_OF_FEATURES = 21
    NUM_OF_NEW_FEATURES = 5
    SINGLE_VALUE_BASED_FEATURE_SIZE = 15

    def __init__(self, inner_env_wrapper: InnerEnvWrapper, datasets: Dict[str, Dataset], columns_to_choose: int,
                 logger: BaseLogger, auc_logger: BaseLogger, dataset_based_feature_cache: DatasetBasedFeatureCache):

        self.num_columns_to_choose = columns_to_choose
        self.datasets = datasets
        self.datasets_names = list(datasets.keys())
        self.actions_space = self.MAX_NUM_OF_FEATURES + self.NUM_OF_NEW_FEATURES

        self.inner_env = inner_env_wrapper

        self.dataset_based_features_cache = dataset_based_feature_cache
        self.value_based_features: Dict[str, np.ndarray] = deserialize_binary_dict(value_based_features_path)
        raw_enriched = deserialize_binary_dict(enriched_value_based_features_path)
        # Use OrderedDict per dataset for LRU eviction (cap in add_value_based_features) to avoid OOM.
        self.enriched_value_based_features = {
            k: OrderedDict(v) if isinstance(v, dict) else OrderedDict() for k, v in raw_enriched.items()
        }
        for cache in self.enriched_value_based_features.values():
            trim_ordered_dict_lru(cache, RL_CACHE_MAX_ENTRIES_PER_DATASET)

        for dataset_name, dataset in datasets.items():
            assert (dataset.getNumOfFeatures() + 1) <= self.MAX_NUM_OF_FEATURES, \
                f"num of features in dataset {dataset_name} should be at most {self.MAX_NUM_OF_FEATURES}"
            current_value_based_feature = self.value_based_features.get(dataset_name, None)
            if current_value_based_feature is not None and self.SINGLE_VALUE_BASED_FEATURE_SIZE * dataset.getNumOfFeatures() != current_value_based_feature.shape[0]:
                del self.value_based_features[dataset_name]
                del self.enriched_value_based_features[dataset_name]
                print(f"Deleted value based features for dataset {dataset_name} . Expected {self.SINGLE_VALUE_BASED_FEATURE_SIZE * dataset.getNumOfFeatures()}, got {current_value_based_feature.shape[0]}")
            add_value_based_features(dataset, self.value_based_features, dataset_name)
            self.enriched_value_based_features.setdefault(dataset_name, OrderedDict())

        # calculate the size of single value based feature for later.
        # When creating state, if the dataset has 15 columns, we need to complete the state with another 5 (20 overall)
        # empty value based features. (15 real features * size + 5 empty zerod features * size)
        # Let's use a hardcoded value for now since it doesn't change a lot
        # random_dataset_name = list(self.datasets.keys())[0]
        # value_based_feature = self.value_based_features[random_dataset_name]
        # self.size_of_single_value_based_feature = int(value_based_feature.shape[0] /
        #                                               (self.datasets[random_dataset_name].getNumOfFeatures() + 1))        

        # to fill in reset
        self.current_dataset_name = ""
        self.current_dataset: Optional[Dataset] = None
        self.selected_features_names: List[str] = []
        self.selected_features_indices: np.ndarray = np.zeros(self.actions_space)
        self.state: np.ndarray = np.ndarray((0,))
        self.cols_chosen_counter = -1 # will be 0 after reset
        self.prev_action: Action = -1
        self.generated_features_names: list[str] = []
        # self.total_reward = 0.0
        self.global_epoch = 0 # will be 0 after reset()

        self.logger = logger
        self.auc_logger = auc_logger
        self.reset()
        # self.global_epoch = 0  # Agent will reset() again

        self.gym_observation_space = spaces.Box(low=-1e+20, high=1e+20, shape=(self.state.shape[0],), dtype=np.float64)
        self.gym_action_space = MaskableDiscrete(self, self.actions_space)
        self.use_inner_env_random_walk = False
        self.temp_previous_dataset: Dataset = None   

    def reset(self, selected_dataset_name: str = None, options: dict = None, seed=0):
        if self.cols_chosen_counter != 0:
        #     return self.state, {}
            self.temp_previous_dataset = self.current_dataset
        if options is not None:
            if 'selected_dataset_name' not in options:
                raise ValueError("StableBaseline's options must have selected_dataset_name key")
            self.current_dataset_name = options['selected_dataset_name']
        elif selected_dataset_name is None:
            self.current_dataset_name = self.datasets_names[self.global_epoch % len(self.datasets_names)]
        else:
            self.current_dataset_name = selected_dataset_name
        self.current_dataset = self.datasets[self.current_dataset_name].replicateDataset()
        self.selected_features_names = []

        self._reset_selected_features_indices()
        self.state = self._build_state(self.dataset_based_features_cache.get_attributes(self.current_dataset),
                                       self.value_based_features[self.current_dataset_name],
                                       self.current_dataset)
        self.cols_chosen_counter = 0
        self.prev_action = -1
        # self.total_reward = 0.0
        # self.generated_features_names: list[str] = []
        # self.global_epoch += 1

        self.logger.end_line()
        self.auc_logger.end_line()

        return self.state, {}

    def _reset_selected_features_indices(self):
        self.selected_features_indices[:] = 0
        unused_cols_start_index = self.current_dataset.getNumOfFeatures()
        self.selected_features_indices[unused_cols_start_index:] = -1

    def sample(self) -> ActionResult:
        random_action = np.random.randint(self.actions_space)
        return self.step(random_action)

    def get_action_space(self) -> int:
        """return number of actions exists"""
        return self.actions_space

    @property
    def observation_space(self):
        return self.gym_observation_space
    @property
    def action_space(self):
        return self.gym_action_space

    def get_observation_space(self) -> int:
        """return size of observation (state) space"""
        return self.state.shape[0]

    def step(self, action: Action) -> ActionResult:
        if self.cols_chosen_counter == 0:
            self.logger.write_to_line([f'ds: {self.current_dataset_name}'])
            self.auc_logger.write_to_line([f'ds: {self.current_dataset_name}'])
            self.generated_features_names.clear() # we use this list to identify success epoch, so don't clear in reset

        (done, reward, new_feature) = self._step_choose_column(action)
        self.logger.write_to_line([f"Chose col {action}", reward])
        # self.total_reward += reward

        if done:
            if new_feature is not None:
                self.generated_features_names.append(new_feature.name)
                state = self._step_add_new_feature_to_dataset(new_feature)
                self._reset_selected_features_indices()
                if len(self.generated_features_names) == self.NUM_OF_NEW_FEATURES:
                    self.logger.end_line()
                else:
                    done = False
            else:
                state = self._rebuild_state()
        else:
            state = self._rebuild_state()
        if not np.isfinite(state).all():
            print(state)
            raise Exception(f'Got state with nan (={np.isnan(state)}) or inf (={(np.isinf(state))})')
        if done:
            self.global_epoch += 1
            self.reset()
        return (state, reward, done, False, {})

    # done and series exists: finished selecting 4 columns and a new feature created
    # done and series doesn't exist: finished selecting 4 columns which are not valid combination (all discrete)
    def _step_choose_column(self, action: Action) -> (bool, float, Optional[pd.Series]):
        new_feature: Optional[pd.Series] = None
        self.cols_chosen_counter += 1
        assert self.selected_features_indices[action] != 1, 'Agent should choose only unselected features'
        assert self.selected_features_indices[action] != -1, 'Agent should not choose features indices out of range'
        assert (action < len(self.current_dataset.df.columns))

        self.selected_features_indices[action] = 1
        self.selected_features_names.append(self.current_dataset.df.columns[action])

        if (self.cols_chosen_counter % self.num_columns_to_choose == 0) and (self.cols_chosen_counter > 0):
            if self._is_all_selected_features_discrete():
                return (True, INVALID_SCORE, None)
            inner_env_res = self.inner_env.inference(
                DatasetWithIndexAndSelectedCols(selected_columns=self.selected_features_names,
                                                dataset=self.current_dataset, extra_features=self.generated_features_names),
                use_random_walk=self.use_inner_env_random_walk)
            inner_env_score, new_feature, auc_score = inner_env_res
            if self._inner_rewards_are_signed():
                # Centering shapers (L2/L7) emit zero-mean rewards; do not clamp negatives to 0.
                score = inner_env_score
            elif inner_env_score > 0.001:
                score = inner_env_score
            else:
                score = NO_SCORE
            action_result = ActionResult(new_state=self.state, reward=score, done=True, partially_done=True)
            self.auc_logger.write_to_line([f'{str(auc_score)}, '])
            self.selected_features_names.clear()
        else:
            action_result = ActionResult(new_state=self.state, reward=VALID_SCORE, done=False, partially_done=False)

        return (action_result.done, action_result.reward, new_feature)

    def _inner_rewards_are_signed(self) -> bool:
        """True when the inner reward shaper produces zero-mean (signed) rewards."""
        shaper = getattr(getattr(self.inner_env, "env", None), "reward_shaper", None)
        return bool(shaper is not None and shaper.signed_rewards)

    def _step_add_new_feature_to_dataset(self, new_feature: pd.Series) -> np.ndarray:
        self.current_dataset.addColumn(new_feature)
        # index = tuple(sorted(self.generated_features_names))
        index = get_index_from_generated_features(self.generated_features_names)
        # dataset_based_attrs = add_dataset_based_feature(self.current_dataset, self.enriched_dataset_based_features[self.current_dataset_name], index)
        dataset_based_attrs = self.dataset_based_features_cache.get_attributes(self.current_dataset, self.generated_features_names)
        value_based_attrs = add_value_based_features(self.current_dataset, self.enriched_value_based_features[self.current_dataset_name], index)
        self.state = self._build_state(dataset_based_attrs, value_based_attrs, self.current_dataset)
        if self.state.shape[0] != 560:
            print(f'state shape: {self.state.shape[0]}, dataset: {self.current_dataset.name}')
        return self.state

    def _is_all_selected_features_discrete(self):
        if Operator.get_dataframe_list_types(self.current_dataset.df[self.selected_features_names]) == \
            4 * [outputType.Discrete]:
            return True
        return False

    def checkpoint(self):
        # Temporarily skip dataset/parent/value serialization; keep only checkpoint and weights.
        # fut1 = self.dataset_based_features_cache.save_cache_async()
        # fut2 = Serializer.binary_serialize_async(value_based_features_path, self.value_based_features)
        # fut3 = Serializer.binary_serialize_async(enriched_value_based_features_path, self.enriched_value_based_features)
        # fut1.result()
        # fut2.result()
        # fut3.result()
        pass

    def close(self):
        self.logger.finish_log()
        self.auc_logger.finish_log()
        self.checkpoint()

    def get_available_actions_vector(self) -> np.ndarray:
        """where vector has +1 - those features already selected
           where vector has -1 - those invalid action (the feature doesn't exist)
           where vector has 0 - available action
           :return new vector where there are 1s for available actions and 0s otherwise"""
        available_actions_vec = np.where(self.selected_features_indices == 0, 1, 0)
        return available_actions_vec

    # endregion

    # region BuildState

    # make sure self.selected_feature has been set with 1's properly before building state
    def _build_state(self, dataset_based_attrs: list, value_based_attrs: np.ndarray, dataset: Dataset) -> np.ndarray:
        return np.concatenate((
            dataset_based_attrs,
            value_based_attrs,
            np.zeros(self.SINGLE_VALUE_BASED_FEATURE_SIZE *
                    int(self.MAX_NUM_OF_FEATURES + self.NUM_OF_NEW_FEATURES - dataset.getNumOfFeatures())),
            self.selected_features_indices
        ))
    # dataset based and value based attributes haven't changed (because we didn't add columns to dataset)
    # only selected columns for future creation of new feature
    def _rebuild_state(self):
        self.state[-(self.MAX_NUM_OF_FEATURES + self.NUM_OF_NEW_FEATURES):] = self.selected_features_indices
        return self.state

    def _get_inbetween_base_features(self, features: List[pd.Series]):
        names = [f.name for f in features]
        oaba = OperatorAssignmentBasedAttributes()
        empty_oa = OperatorAssignment([], [], Operator(), None)
        inbetween_features = []
        for i, feature in enumerate(features):
            df = pd.DataFrame(features[:i] + features[i + 1:] + [features[i]]).T
            fold = Fold(feature.unique().tolist(), False)
            dataset = Dataset(df, [fold], feature.name, '', Properties.randomSeed,
                              Properties.maxNumberOfDiscreteValuesForInclusionInSet)
            attributes_infos = oaba.getGeneratedAttributeValuesMetaFeatures(dataset, empty_oa, feature)
            self._add_is_discrete_to_feature(attributes_infos, feature)
            attributes_values = [attr.value for attr in attributes_infos.values()]
            inbetween_features.append(attributes_values)
        return np.concatenate(inbetween_features)

    def _add_is_discrete_to_feature(self, attr_info: Dict[int, AttributeInfo], col: pd.Series):
        is_discrete_value = 1 if pd.api.types.is_integer_dtype(col) else -1
        attr_info[len(attr_info)] = AttributeInfo("isOutputDiscrete", outputType.Discrete, is_discrete_value, 2)

    # endregion