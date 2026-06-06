"""
Pickle-safe pool entry for ``benchmark_openfe`` (``ProcessPoolExecutor``).

``benchmark_openfe.py`` is often run as a script (``__main__``), so top-level functions there
are not reliably picklable for worker processes. This module imports the benchmark logic by
file path under a synthetic module name.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

_CACHED_BENCH = None


def _benchmark_module(repo_root: str):
    global _CACHED_BENCH
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if _CACHED_BENCH is None:
        bench_path = Path(__file__).resolve().parent / "benchmark_openfe.py"
        spec = importlib.util.spec_from_file_location(
            "_openfe_benchmark_impl", bench_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load benchmark from {bench_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHED_BENCH = mod
    return _CACHED_BENCH


def pool_entry(
    payload: Tuple[
        str,
        str,
        pd.DataFrame,
        List[str],
        List[str],
        str,
        int,
        int,
        int,
        bool,
    ],
) -> dict:
    (
        repo_root,
        name,
        df,
        features,
        discrete,
        target,
        random_state,
        openfe_n_jobs,
        openfe_n_data_blocks,
        openfe_verbose,
    ) = payload
    mod = _benchmark_module(repo_root)
    return mod.run_single_dataset(
        name,
        df,
        features,
        discrete,
        target,
        random_state,
        openfe_n_jobs,
        openfe_n_data_blocks,
        openfe_verbose,
    )
