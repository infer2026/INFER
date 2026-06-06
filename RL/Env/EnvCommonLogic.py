from collections import OrderedDict
from typing import Any, Dict, Hashable, Iterable, Set

import numpy as np
import pandas as pd

from Data.Dataset import Dataset
from Data.Fold import Fold
from Evaluation.AttributeInfo import AttributeInfo
from Evaluation.OperatorAssignment import OperatorAssignment
from Evaluation.OperatorAssignmentBasedAttributes import OperatorAssignmentBasedAttributes
from Operators.Operator import Operator, outputType
from RL.config import RL_CACHE_MAX_ENTRIES_PER_DATASET
from Utils.Serializer import Serializer


value_based_features_path = "runs/FeaturesCache/value_features.cache"
enriched_value_based_features_path = "runs/FeaturesCache/enriched_value_features.cache"

MAX_ENRICHED_VALUE_ENTRIES_PER_DATASET = RL_CACHE_MAX_ENTRIES_PER_DATASET


def trim_ordered_dict_lru(
    cache: OrderedDict,
    max_entries: int,
    protected_keys: Set[Hashable] | frozenset = frozenset(),
) -> None:
    """Evict oldest LRU entries until ``len(cache) <= max_entries``, skipping protected keys."""
    while len(cache) > max_entries:
        evicted = False
        for key in cache:
            if key not in protected_keys:
                del cache[key]
                evicted = True
                break
        if not evicted:
            break


def trim_enriched_entries_lru(
    cache: OrderedDict,
    max_enriched: int,
    protected_keys: Set[Hashable] | frozenset = frozenset(),
) -> None:
    """Evict oldest entries until non-protected count is below ``max_enriched``."""
    while sum(1 for key in cache if key not in protected_keys) >= max_enriched:
        evicted = False
        for key in cache:
            if key not in protected_keys:
                del cache[key]
                evicted = True
                break
        if not evicted:
            break
# def add_dataset_based_feature(dataset: Dataset, dataset_based_features_dict: dict[Hashable, Any], feature_name: Hashable) -> list:
#     if dataset.name in dataset_based_features_dict:
#         return dataset_based_features_dict[feature_name]
#
#     dba = DatasetBasedAttributes()
#     dataset_based_features_dict[feature_name] = \
#         [attr_info.value for attr_info in dba.getDatasetBasedFeatures(dataset, Properties.classifier).values()]
#     return dataset_based_features_dict[feature_name]


def get_index_from_generated_features(additional_features: Iterable[str]):
    index = tuple(sorted([feature.rstrip('*') for feature in additional_features]))
    return index

def add_value_based_features(
    dataset: Dataset,
    value_based_features_dict: dict[Hashable, Any],
    index: tuple[str, ...],
) -> np.ndarray:
    if index in value_based_features_dict:
        if isinstance(value_based_features_dict, OrderedDict):
            value_based_features_dict.move_to_end(index)
        return value_based_features_dict[index]

    oaba = OperatorAssignmentBasedAttributes()
    empty_oa = OperatorAssignment([], [], Operator(), None)
    inbetween_features = []
    for i, feature_name in enumerate(dataset.df.columns):
        # df = pd.DataFrame(features[:i] + features[i + 1:] + [features[i]]).T
        # fold = dataset.folds
        # dataset = Dataset(dataset.df, fold, feature_name, '', Properties.randomSeed,
        #                   Properties.maxNumberOfDiscreteValuesForInclusionInSet)
        attributes_infos = oaba.getGeneratedAttributeValuesMetaFeatures(dataset, empty_oa, dataset.df[feature_name])
        _add_is_discrete_to_feature(attributes_infos, dataset.df[feature_name])
        attributes_values = [attr.value for attr in attributes_infos.values()]
        inbetween_features.append(attributes_values)

    value_based_feat_attr = np.concatenate(inbetween_features)
    # Cache to avoid recomputation; cap size to avoid OOM during outer agent training.
    if isinstance(index, str) or len(index) <= 3:
        cache = value_based_features_dict
        if MAX_ENRICHED_VALUE_ENTRIES_PER_DATASET is not None and isinstance(cache, OrderedDict):
            while len(cache) >= MAX_ENRICHED_VALUE_ENTRIES_PER_DATASET:
                cache.popitem(last=False)
        cache[index] = value_based_feat_attr
    return value_based_feat_attr

def _add_is_discrete_to_feature(attr_info: Dict[int, AttributeInfo], col: pd.Series):
    is_discrete_value = 1 if pd.api.types.is_integer_dtype(col) else -1
    attr_info[len(attr_info)] = AttributeInfo("isOutputDiscrete", outputType.Discrete, is_discrete_value, 2)


# dataset based feature used by both inner and outer Envs
# def get_dataset_based_features(datasets: list[Dataset], dataset_based_feature_cache_filepath: str):
#     (exists, res) = Serializer.binary_deserialize(dataset_based_feature_cache_filepath)
#     dataset_based_features: dict[str, list] = res.copy() if exists else {}
#     for dataset in datasets:
#         if dataset.name in dataset_based_features:
#             continue
#         dba = DatasetBasedAttributes()
#         dataset_based_features[dataset.name] = \
#             [attr_info.value for attr_info in dba.getDatasetBasedFeatures(dataset, Properties.classifier).values()]
#     if (res is None) or (res.keys() != dataset_based_features.keys()):
#         Serializer.binary_serialize(dataset_based_feature_cache_filepath, dataset_based_features)
#     return dataset_based_features

# if file doesn't exist, return empty dict
def deserialize_binary_dict(serialized_binary_dict_filepath: str) -> dict[str, Any]:
    (exists, res) = Serializer.binary_deserialize(serialized_binary_dict_filepath)
    if exists:
        assert isinstance(res, dict), 'Deserialized binary object is not a dict'
        return res
    else:
        return {}