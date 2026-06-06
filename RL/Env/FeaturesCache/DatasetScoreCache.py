import concurrent
import math
from collections import OrderedDict
from os.path import join, isdir
from typing import Hashable, NamedTuple, Sequence

import pandas as pd

from Data.Dataset import Dataset
from Evaluation.Classifiers.Classifier import ClassifierFactory
from Properties import Properties
# from Evaluation.Classifiers.DTClassifier import DTClassifier
from RL.Env.EnvCommonLogic import get_index_from_generated_features, trim_enriched_entries_lru
from RL.config import RL_CACHE_MAX_ENTRIES_PER_DATASET
from Utils.Serializer import Serializer

INITIAL_SCORE_INDEX = ''

MAX_SCORE_ENTRIES_PER_DATASET = RL_CACHE_MAX_ENTRIES_PER_DATASET


class ScoreMetrics(NamedTuple):
    """Classifier-quality metrics produced from a single fit. ``logloss``/``f1``
    are ``nan`` when only AUC was computed (e.g. migrated legacy cache entries)."""
    auc: float
    logloss: float = float('nan')
    f1: float = float('nan')

    @staticmethod
    def from_value(value) -> "ScoreMetrics":
        """Coerce a cached value (float from legacy caches, or ScoreMetrics) into ScoreMetrics."""
        if isinstance(value, ScoreMetrics):
            return value
        return ScoreMetrics(auc=float(value))

    def has_full_metrics(self) -> bool:
        return not (math.isnan(self.logloss) or math.isnan(self.f1))


def _scores_per_dataset_to_ordered(raw: dict[str, dict]) -> dict[str, OrderedDict[Hashable, ScoreMetrics]]:
    return {dataset_name: OrderedDict(per_dataset) for dataset_name, per_dataset in raw.items()}


def _enriched_score_count(cache: OrderedDict[Hashable, ScoreMetrics]) -> int:
    return sum(1 for key in cache if key != INITIAL_SCORE_INDEX)


def _evict_oldest_enriched_score(cache: OrderedDict[Hashable, ScoreMetrics]) -> None:
    trim_enriched_entries_lru(cache, MAX_SCORE_ENTRIES_PER_DATASET, frozenset({INITIAL_SCORE_INDEX}))


class DatasetScoreCache:

    def __init__(self, dataset_score_cache_folderpath: str, datasets: list[Dataset]):
        if not isdir(dataset_score_cache_folderpath):
            raise FileNotFoundError(f'Dataset score cache folderpath "{dataset_score_cache_folderpath}" does not exist')

        # v2 cache stores ScoreMetrics tuples; legacy cache stored bare AUC floats.
        self._dataset_score_cache_filepath = join(dataset_score_cache_folderpath,
                                                     f'dataset_relative_score_metrics_{Properties.classifier}.cache')
        self._legacy_cache_filepath = join(dataset_score_cache_folderpath,
                                            f'dataset_relative_score_{Properties.classifier}.cache')
        self._initial_dataset_scores: dict[str, ScoreMetrics] = {}
        # self.classifier_name = classifier_name

        (exists_v2, res) = Serializer.binary_deserialize(self._dataset_score_cache_filepath)
        if exists_v2:
            self._dataset_scores = _scores_per_dataset_to_ordered(res)
        else:
            self._dataset_scores = _scores_per_dataset_to_ordered(self._migrate_legacy_cache())

        for cache in self._dataset_scores.values():
            trim_enriched_entries_lru(cache, MAX_SCORE_ENTRIES_PER_DATASET, frozenset({INITIAL_SCORE_INDEX}))

        scores_changed = False
        for dataset in datasets:
            self._dataset_scores.setdefault(dataset.name, OrderedDict())
            cached_initial = self._dataset_scores[dataset.name].get(INITIAL_SCORE_INDEX)
            if cached_initial is not None:
                self._initial_dataset_scores[dataset.name] = ScoreMetrics.from_value(cached_initial)
            else:
                initial_score = self._get_score_metrics(dataset, dataset.df)
                self._initial_dataset_scores[dataset.name] = initial_score
                self._dataset_scores[dataset.name][INITIAL_SCORE_INDEX] = initial_score
                scores_changed = True

        # if scores_changed:
        #     self.save_cache()

    def _migrate_legacy_cache(self) -> dict[str, OrderedDict[Hashable, ScoreMetrics]]:
        """Load legacy AUC-only cache (if present) and wrap floats as ScoreMetrics."""
        (legacy_exists, legacy) = Serializer.binary_deserialize(self._legacy_cache_filepath)
        if not legacy_exists:
            return {}
        return {
            dataset_name: OrderedDict(
                (index, ScoreMetrics.from_value(value)) for index, value in per_index.items()
            )
            for dataset_name, per_index in legacy.items()
        }

    def get_score(self, dataset: Dataset, df: pd.DataFrame, additional_features: Sequence[str] = None) -> float:
        """Return the (cached) AUC. Backwards-compatible scalar entry point."""
        return self.get_score_metrics(dataset, df, additional_features).auc

    def get_score_metrics(self, dataset: Dataset, df: pd.DataFrame,
                          additional_features: Sequence[str] = None,
                          require_full: bool = False) -> ScoreMetrics:
        """Return full classifier metrics (AUC + log-loss + F1) for the given df.

        When ``require_full`` is True and a cached entry only has AUC (legacy
        migration), the classifier is re-evaluated to populate log-loss / F1.
        """
        if dataset.name not in self._dataset_scores:
            self._dataset_scores[dataset.name] = OrderedDict()

        cache = self._dataset_scores[dataset.name]

        if (additional_features is None) or (len(additional_features) == 0):
            cached_initial = self._initial_dataset_scores.get(dataset.name)
            if cached_initial is None or (require_full and not cached_initial.has_full_metrics()):
                cached_initial = self._get_score_metrics(dataset, df)
                self._initial_dataset_scores[dataset.name] = cached_initial
                cache[INITIAL_SCORE_INDEX] = cached_initial
                cache.move_to_end(INITIAL_SCORE_INDEX)
            return cached_initial

        index = get_index_from_generated_features(additional_features)
        cached = cache.get(index)
        if cached is not None and not (require_full and not cached.has_full_metrics()):
            cache.move_to_end(index)
            return cached

        cached = self._get_score_metrics(dataset, df)
        _evict_oldest_enriched_score(cache)
        cache[index] = cached
        return cached

    def _get_score_metrics(self, dataset: Dataset, df: pd.DataFrame) -> ScoreMetrics:
        """ warning: dataset is being used only for training/test indices.
            Internal df is different from df"""
        classifier = ClassifierFactory.create()
        classifier.buildClassifier(df.iloc[dataset.getIndicesOfTrainingInstances(), :])

        test_set = df.iloc[dataset.getIndicesOfTestInstances(), :]
        evaluation_info = classifier.evaluateClassifier(test_set)


        logloss = evaluation_info.get_log_loss()
        f1 = evaluation_info.get_f1_score()

        return ScoreMetrics(auc=float(evaluation_info.get_roc_auc_score()), logloss=logloss, f1=f1)

    def _get_score(self, dataset: Dataset, df: pd.DataFrame) -> float:
        return self._get_score_metrics(dataset, df).auc

    def save_cache(self):
        Serializer.binary_serialize(self._dataset_score_cache_filepath, self._dataset_scores)

    def save_cache_async(self) -> concurrent.futures.Future:
        return Serializer.binary_serialize_async(self._dataset_score_cache_filepath, self._dataset_scores)
