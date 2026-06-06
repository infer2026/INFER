from __future__ import annotations

import concurrent
import gc
import os
from collections import OrderedDict
from os.path import join
# import multiprocessing
# from multiprocessing import Pool
# from threading import Lock
from typing import Hashable

from Data.Dataset import Dataset
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from Properties import Properties
from RL.Env.EnvCommonLogic import get_index_from_generated_features, trim_ordered_dict_lru
from RL.config import RL_CACHE_MAX_ENTRIES_PER_DATASET
from Utils.Serializer import Serializer

MAX_ENRICHED_ENTRIES_PER_DATASET = RL_CACHE_MAX_ENTRIES_PER_DATASET

_EnrichedDatasetAttrsMap = dict[str, OrderedDict[Hashable, list]]


class DatasetBasedFeatureCache:

    def __init__(self, datasets: list[Dataset], dataset_based_feature_cache_folderpath: str):
        assert Properties.classifier != '', "Classifier is not set"
        self._max_enriched_per_dataset = MAX_ENRICHED_ENTRIES_PER_DATASET
        os.makedirs(dataset_based_feature_cache_folderpath, exist_ok=True)
        self._initial_dataset_based_feature_cache_filepath = join(dataset_based_feature_cache_folderpath,
                                                f'dataset_based_feature_initial_{Properties.classifier}.cache')
        self._enriched_dataset_based_feature_cache_filepath = join(dataset_based_feature_cache_folderpath,
                                                f'dataset_based_feature_enriched_{Properties.classifier}.cache')
        self.initial_datasets_based_attrs: dict[str, list] = {}
        self.enriched_datasets_based_attrs: _EnrichedDatasetAttrsMap = {}

        # load enriched dataset based features (use OrderedDict for LRU eviction)
        (exists, res) = Serializer.binary_deserialize(self._enriched_dataset_based_feature_cache_filepath)
        if exists and res:
            self.enriched_datasets_based_attrs = {
                ds: OrderedDict(res.get(ds, {})) for ds in res
            }
            for cache in self.enriched_datasets_based_attrs.values():
                trim_ordered_dict_lru(cache, self._max_enriched_per_dataset)
        for dataset in datasets:
            self.enriched_datasets_based_attrs.setdefault(dataset.name, OrderedDict())

        # load initial dataset based features
        (exists, res) = Serializer.binary_deserialize(self._initial_dataset_based_feature_cache_filepath)
        if exists:
            self.initial_datasets_based_attrs = res.copy()
        for dataset in datasets:
            if dataset.name in self.initial_datasets_based_attrs:
                continue
            dba = DatasetBasedAttributes()
            self.initial_datasets_based_attrs[dataset.name] = \
                [attr_info.value for attr_info in
                 dba.getDatasetBasedFeatures(dataset, Properties.classifier).values()]
        if (res is None) or not (res | self.initial_datasets_based_attrs == res):
            Serializer.binary_serialize(self._initial_dataset_based_feature_cache_filepath, self.initial_datasets_based_attrs)

    def get_attributes(self, dataset: Dataset, additional_features: list[str] = None) -> list:
        if additional_features is None or len(additional_features) == 0:
            return self.initial_datasets_based_attrs[dataset.name]

        # index = tuple(sorted(additional_features))
        index = get_index_from_generated_features(additional_features)
        cache = self.enriched_datasets_based_attrs[dataset.name]
        if index in cache:
            cache.move_to_end(index)  # LRU: mark as recently used
            return cache[index]

        attributes_values = self._calc_attributes(dataset)
        while len(cache) >= self._max_enriched_per_dataset:
            cache.popitem(last=False)
        cache[index] = attributes_values
        return attributes_values

    @staticmethod
    def _calc_attributes(dataset: Dataset):
        dba = DatasetBasedAttributes()
        attributes_values = [attr_info.value for attr_info in dba.getDatasetBasedFeatures(dataset, Properties.classifier).values()]
        return attributes_values

    def save_cache(self):
        Serializer.binary_serialize(self._initial_dataset_based_feature_cache_filepath,
                                    self.initial_datasets_based_attrs)
        Serializer.binary_serialize(self._enriched_dataset_based_feature_cache_filepath,
                                    self.enriched_datasets_based_attrs)

    def save_cache_async(self) -> concurrent.futures.Future:
        fut1 = Serializer.binary_serialize_async(self._initial_dataset_based_feature_cache_filepath,
                                                 self.initial_datasets_based_attrs)
        fut2 = Serializer.binary_serialize_async(self._enriched_dataset_based_feature_cache_filepath,
                                                 self.enriched_datasets_based_attrs)

        def _wait_for_both(f1, f2):
            f1.result()
            f2.result()
            gc.collect()
            return True

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_wait_for_both, fut1, fut2)
        executor.shutdown(wait=False)
        return future
