"""
Consistency of _calculate_metrics_for_columns under ThreadPoolExecutor vs sequential.

Runs once with Properties.classifier RandomForest and once with XGBoost.
Intended for free-threaded CPython (GIL disabled). Skips automatically otherwise.
Run from repo root: PYTHONPATH=. python -m unittest Tests.TestAnalyzePklAucMetricsThreading -v
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from Properties import Properties
from RL.DatasetUtils import get_dataset
from RL.scripts.AnalyzePklAuc import (
    MetricsResult,
    _calculate_metrics_for_columns,
    get_real_cpu_count,
)
from Utils.Logger import LogLevel, Logger


def _free_threaded_gil_disabled() -> bool:
    return hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled()


def _metrics_allclose(
    a: MetricsResult, b: MetricsResult, *, rtol: float = 1e-14, atol: float = 1e-14
) -> bool:
    def field_ok(x: float, y: float) -> bool:
        if np.isnan(x) and np.isnan(y):
            return True
        return np.isclose(x, y, rtol=rtol, atol=atol)

    return (
        field_ok(a.auc, b.auc)
        and field_ok(a.accuracy, b.accuracy)
        and field_ok(a.f1, b.f1)
    )


def _load_few_datasets(max_datasets: int = 3) -> list:
    repo = Path(__file__).resolve().parents[1]
    rl = repo / "RL"
    fold_path = rl / "scripts/kfolds/60_datasets/fold_1_train.txt"
    if not fold_path.is_file():
        raise unittest.SkipTest(f"Fold list missing: {fold_path}")

    with open(fold_path, encoding="utf-8") as f:
        rel_paths = [line.strip() for line in f if line.strip()]

    old = os.getcwd()
    try:
        os.chdir(rl)
        out = []
        for rel in rel_paths:
            if len(out) >= max_datasets:
                break
            if not os.path.exists(rel):
                continue
            dataset = get_dataset(rel)
            if dataset is not None:
                out.append(dataset)
    finally:
        os.chdir(old)

    if len(out) < max_datasets:
        raise unittest.SkipTest(
            f"Need at least {max_datasets} loadable datasets from top of fold list, got {len(out)}"
        )
    return out


def _metrics_for_dataset(dataset) -> tuple[str, MetricsResult]:
    target = dataset.getTargetClassColumn().name
    cols = dataset.getAllColumnsName(False)
    m = _calculate_metrics_for_columns(dataset.df, cols, target, classifier_n_jobs=1)
    return (dataset.name, m)


@unittest.skipUnless(
    _free_threaded_gil_disabled(),
    "Requires free-threaded CPython with GIL disabled (e.g. python3.14t)",
)
class TestAnalyzePklAucMetricsThreading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._prev_classifier = Properties.classifier
        cls._datasets = _load_few_datasets(10)
        cls._log_level = Logger._log_level
        Logger.set_log_level(LogLevel.ERROR)

    @classmethod
    def tearDownClass(cls):
        Properties.classifier = cls._prev_classifier
        Logger.set_log_level(cls._log_level)

    def _assert_sequential_matches_parallel(
        self,
        classifier_name: str,
        *,
        rtol: float = 1e-14,
        atol: float = 1e-14,
    ) -> None:
        Properties.classifier = classifier_name
        datasets = self._datasets

        sequential: dict[str, MetricsResult] = {}
        t0 = time.perf_counter()
        for d in datasets:
            name, m = _metrics_for_dataset(d)
            sequential[name] = m
        t_seq = time.perf_counter() - t0

        n_workers = min(len(datasets), get_real_cpu_count())
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            parallel_list = list(ex.map(_metrics_for_dataset, datasets))
        t_par = time.perf_counter() - t0
        parallel = dict(parallel_list)

        print(
            f"\n[{classifier_name}] _calculate_metrics_for_columns "
            f"({len(datasets)} datasets, ThreadPoolExecutor max_workers={n_workers}): "
            f"sequential {t_seq:.3f}s, parallel {t_par:.3f}s"
        )

        self.assertEqual(set(sequential.keys()), set(parallel.keys()))
        for name in sequential:
            with self.subTest(classifier=classifier_name, dataset=name):
                self.assertTrue(
                    _metrics_allclose(
                        sequential[name], parallel[name], rtol=rtol, atol=atol
                    ),
                    msg=(
                        f"{name}: sequential={sequential[name]} parallel={parallel[name]}"
                    ),
                )

    def test_thread_pool_matches_sequential_random_forest(self):
        self._assert_sequential_matches_parallel("RandomForest")

    def test_thread_pool_matches_sequential_xgboost(self):
        # Slightly looser tolerance: native code may differ in the last bits across threads.
        self._assert_sequential_matches_parallel("XGBoost", rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
