"""
LLM-FE benchmark aligned with RL/scripts/AnalyzePklAuc.py dataset loading and metrics.

Loads the same Dataset objects as AnalyzePklAuc (fold list files under RL/scripts/kfolds/...,
paths relative to the RL/ directory). For each dataset: 5-fold stratified CV (random_state=42),
mean AUC / accuracy / weighted F1 via EvaluationInfo (binary classification only).

Baseline: original feature columns with RandomForest and XGBoost (ClassifierFactory).

LLM-FE (https://github.com/nikhilsab/LLMFE), per outer CV fold, no test leakage:
  - Encode/fill features using the **training fold only** (string columns factorized with train
    uniques; unknown test levels mapped to -1; numeric NaNs filled with train median / 0).
  - Run the upstream ``pipeline.main`` loop (evolution + ``Sampler``) on the encoded train
    matrix and encoded labels only; ``max_sample_nums`` caps LLM proposals (upstream stops when
    the global sample counter reaches ``max_sample_nums // 5``).
  - Take the best-scoring ``modify_features`` body across islands, merge into the generic
    specification template, then execute **only** ``modify_features`` on the same encoded
    train/test frames to build augmented train/test for RF/XGB (same as OpenFE/Autofeat flow).

Evaluation uses your repo's ClassifierFactory (encoding/hyperparameters as elsewhere).

Prerequisites
  - Clone the official repo into this folder (default)::

        git clone https://github.com/nikhilsab/LLMFE.git RL/other_work/llmfe/vendor/LLMFE

  - Python 3.11 or 3.12 venv recommended (see ``requirements-benchmark.txt``). If the repo-root
    ``.venv`` is free-threaded 3.14, use e.g. ``.venv312`` here and point the IDE kernel at
    ``RL/other_work/llmfe/.venv312/bin/python``.

  - API mode: pass ``--use-api``. Real OpenAI: set ``API_KEY`` (upstream hardcodes
    ``api.openai.com``). **Ollama / local OpenAI-compatible** (e.g. ``http://host:9987``): pass
    ``--openai-base-url http://HOST:PORT/v1`` and ``--api-model`` matching ``ollama list`` (e.g.
    ``llama3.1:8b``); ``API_KEY`` is optional (sent as ``Bearer ollama`` if unset).

Run from repository root (EKpy) with PYTHONPATH so imports resolve::

    cd /path/to/EKpy
    export API_KEY=sk-...   # real OpenAI only
    PYTHONPATH=. RL/other_work/llmfe/.venv312/bin/python RL/other_work/llmfe/benchmark_llmfe.py \\
        --use-api --output RL/other_work/llmfe/llmfe_benchmark_results.csv

Ollama (or any OpenAI-compatible server) on another host::

    PYTHONPATH=. .../benchmark_llmfe.py --data-source llmfe-repo --datasets blood \\
        --use-api --openai-base-url http://132.72.180.71:9987/v1 --api-model llama3.1:8b

Smoke test (no LLM / no API; identity proposals only)::

    PYTHONPATH=. .../benchmark_llmfe.py --mock-llm-identity --max-datasets 1 --max-llm-samples 25

Baseline-only (datasets + CV, no LLM-FE import)::

    PYTHONPATH=. .../benchmark_llmfe.py --baseline-only --max-datasets 1

Upstream LLM-FE release data (CSV + ``*-metadata.json`` under the cloned repo, task-specific
``specs/specification_<name>.txt`` when present)::

    PYTHONPATH=. .../benchmark_llmfe.py --data-source llmfe-repo --datasets adult bank \\
        --use-api

This mirrors ``vendor/LLMFE/main.py`` preprocessing (including shared LabelEncoder across string
columns) and passes JSON metadata into the experience buffer / sampler for prompts. Regression
tasks in the upstream list are skipped here because we report ROC AUC with binary classifiers.
To reproduce the authors' evolution **only** (logs under ``./logs``), run their ``main.py`` from
inside the clone with ``--spec_path`` and a local OpenAI-compatible server or ``--use_api``; this
script adds ExploreKit-style RF/XGB evaluation on top of the same data layout.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from Data.Dataset import Dataset
from Evaluation.Classifiers.Classifier import ClassifierFactory
from RL.DatasetUtils import get_datasets_from_file
from Utils.Logger import Logger

MetricsTriple = Tuple[float, float, float]

# Same regression subset as vendor/LLMFE/main.py (StratifiedKFold vs KFold).
LLMFE_UPSTREAM_REGRESSION_NAMES = frozenset(
    {"forest-fires", "housing", "insurance", "bike", "wine", "crab"}
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _rl_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bench_dir() -> Path:
    return Path(__file__).resolve().parent


def default_llmfe_root() -> Path:
    return _bench_dir() / "vendor" / "LLMFE"


def load_original_datasets_from_kfold(
    rl_dir: Path, kfold_dir_relative: str
) -> Dict[str, Dataset]:
    """
    Same pattern as AnalyzePklAuc._get_original_datasets_from_kfold: union of datasets listed
    in fold_1_train.txt and fold_1_test.txt. Paths inside those files are relative to rl_dir.
    """
    kfold_dir_relative = kfold_dir_relative.strip().strip("/")
    fold_names = ("fold_1_train.txt", "fold_1_test.txt")
    datasets: Dict[str, Dataset] = {}
    old = os.getcwd()
    try:
        os.chdir(rl_dir)
        for name in fold_names:
            rel = f"{kfold_dir_relative}/{name}"
            p = Path(rel)
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing fold list (cwd must resolve paths under RL/). Expected file: "
                    f"{(rl_dir / rel).resolve()}"
                )
            for d in get_datasets_from_file(rel):
                datasets[d.name] = d
    finally:
        os.chdir(old)
    return datasets


def list_llmfe_repo_problem_names(data_dir: Path) -> List[str]:
    """Stem of each ``*.csv`` in the upstream ``data/`` directory (excludes README etc.)."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"LLM-FE data directory not found: {data_dir.resolve()}")
    names = sorted(
        p.stem for p in data_dir.glob("*.csv") if p.is_file() and not p.name.startswith(".")
    )
    return names


def load_llmfe_repo_metadata_json(data_dir: Path, problem_name: str) -> Dict[str, Any]:
    path = data_dir / f"{problem_name}-metadata.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        Logger.Warn(f"{problem_name}: invalid metadata JSON {path}: {e}")
        return {}


def _sanitize_single_column_label(label: str) -> str:
    """Map CSV headers (hyphens, spaces) to snake_case-style names LLMs typically emit."""
    base = str(label).strip().replace(" ", "_").replace("-", "_")
    while "__" in base:
        base = base.replace("__", "_")
    return base if base else "col"


def sanitize_dataframe_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column labels so ``modify_features`` code using snake_case matches ``df_input``.

    Upstream CSVs often use hyphens (e.g. ``capital-gain``, ``native-country``); evolved code
    often uses ``capital_gain`` / ``native_country``, causing KeyError.
    """
    out = df.copy()
    counts: Dict[str, int] = {}
    new_cols: List[str] = []
    for c in out.columns:
        base = _sanitize_single_column_label(c)
        n = counts.get(base, 0)
        counts[base] = n + 1
        new_cols.append(base if n == 0 else f"{base}_{n}")
    out.columns = new_cols
    return out


def sanitize_llmfe_metadata_keys(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Align ``*-metadata.json`` keys with :func:`sanitize_dataframe_column_names`."""
    if not meta:
        return {}
    counts: Dict[str, int] = {}
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        base = _sanitize_single_column_label(str(k))
        n = counts.get(base, 0)
        counts[base] = n + 1
        key = base if n == 0 else f"{base}_{n}"
        out[key] = v
    return out


def resolve_llmfe_upstream_spec_path(llmfe_root: Path, problem_name: str) -> Optional[Path]:
    p = llmfe_root / "specs" / f"specification_{problem_name}.txt"
    return p if p.is_file() else None


def _upstream_is_categorical(x: pd.Series) -> bool:
    """Same logic as ``vendor/LLMFE/utils.py:is_categorical`` (no import of that module)."""
    from pandas.api.types import is_string_dtype

    x = x.convert_dtypes()
    if is_string_dtype(x):
        return True
    if set(x.dropna()) == {0, 1}:
        return True
    if pd.api.types.is_numeric_dtype(x):
        return False
    return True


def prepare_X_y_upstream_main_style(
    df_raw: pd.DataFrame, target_col: str, *, is_regression: bool
) -> Tuple[pd.DataFrame, np.ndarray, List[bool]]:
    """
    Match ``vendor/LLMFE/main.py``: last column is target; one LabelEncoder reused for all
    string columns in X; X.fillna(0); classification y label-encoded.
    """
    is_cat = [
        _upstream_is_categorical(df_raw.iloc[:, i]) for i in range(df_raw.shape[1])
    ][:-1]
    X = df_raw.drop(columns=[target_col]).convert_dtypes()
    y = df_raw[target_col].to_numpy()
    le = LabelEncoder()
    for col in X.columns:
        if X[col].dtype == "string" or pd.api.types.is_string_dtype(X[col]):
            X[col] = le.fit_transform(X[col].astype(str))
    X = X.fillna(0)
    if is_regression:
        y_out = np.asarray(y, dtype=float)
    else:
        y_out = le.fit_transform(y)
    return X.reset_index(drop=True), y_out, is_cat


def assert_no_nulls(df: pd.DataFrame, context: str) -> None:
    if df.isna().any().any():
        null_cols = df.columns[df.isna().any()].tolist()
        raise AssertionError(f"{context}: null values in columns {null_cols}")


def dataframe_for_classifier_factory(df: pd.DataFrame) -> pd.DataFrame:
    """
    ClassifierFactory uses sklearn ColumnTransformer; pandas 3 can use ``StringDtype`` for
    column *labels* or cells, which triggers ``TypeError`` in sklearn 1.5's column routing
    (``np.issubdtype`` on a string index dtype).
    """
    out = df.copy()
    out.columns = pd.Index([str(c) for c in out.columns], dtype=object)
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]):
            out[col] = out[col].astype(object)
    return out


def ensure_target_last(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c != target_column]
    cols.append(target_column)
    return df[cols].reset_index(drop=True)


def encode_features_train_test_no_leak(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric/string preprocessing for LLM-FE inputs; encoders fit on train only."""
    tr = X_train.copy().convert_dtypes()
    te = X_test.copy().convert_dtypes()
    for col in tr.columns:
        if pd.api.types.is_numeric_dtype(tr[col]):
            med = tr[col].median()
            if pd.isna(med):
                med = 0.0
            tr[col] = tr[col].fillna(med)
            te[col] = te[col].fillna(med)
        else:
            s_tr = tr[col].astype(str).fillna("__na__")
            codes, uniques = pd.factorize(s_tr, sort=True)
            tr[col] = codes
            mapping = {u: i for i, u in enumerate(uniques)}
            te[col] = (
                te[col].astype(str).fillna("__na__").map(mapping).fillna(-1).astype(np.int64)
            )
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def align_augmented_feature_frames(
    X_train_aug: pd.DataFrame, X_test_aug: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_cols = sorted(set(X_train_aug.columns) | set(X_test_aug.columns))
    X_tr = X_train_aug.reindex(columns=all_cols, fill_value=0)
    X_te = X_test_aug.reindex(columns=all_cols, fill_value=0)
    return X_tr, X_te


def demote_float_categories_for_xgboost(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_column: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tr = train_df.copy()
    te = test_df.copy()
    for col in tr.columns:
        if col == target_column:
            continue
        if isinstance(tr[col].dtype, pd.CategoricalDtype):
            num_tr = pd.to_numeric(tr[col], errors="coerce")
            num_te = pd.to_numeric(te[col], errors="coerce")
            if num_tr.notna().any():
                tr[col] = num_tr
                te[col] = num_te
            else:
                tr[col] = tr[col].astype(str)
                te[col] = te[col].astype(str)
    return tr, te


def stratified_cv_metrics(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    classifier_name: str,
    random_state: int,
    classifier_n_jobs: Optional[int] = None,
) -> MetricsTriple:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_scores: List[float] = []
    acc_scores: List[float] = []
    f1_scores: List[float] = []
    selected = feature_columns + [target_column]
    subset = df[selected].copy()

    for train_idx, test_idx in skf.split(subset, subset[target_column]):
        train_df = subset.iloc[train_idx].copy()
        test_df = subset.iloc[test_idx].copy()
        clf = ClassifierFactory.create(classifier_name, n_jobs=classifier_n_jobs)
        clf.buildClassifier(train_df)
        info = clf.evaluateClassifier(test_df)
        auc_scores.append(info.get_roc_auc_score())
        acc_scores.append(info.get_accuracy_score())
        f1_scores.append(info.get_f1_score())

    return (
        float(np.mean(auc_scores)),
        float(np.mean(acc_scores)),
        float(np.mean(f1_scores)),
    )


def _apply_modify_source(modify_source: str, X: pd.DataFrame) -> pd.DataFrame:
    # Evolved code often uses sklearn helpers without importing (matches upstream evaluate style).
    g: Dict[str, Any] = {"pd": pd, "np": np, "LabelEncoder": LabelEncoder}
    exec(modify_source, g, g)
    fn = g.get("modify_features")
    if fn is None:
        raise RuntimeError("modify_features not defined after exec")
    out = fn(X.copy())
    if not isinstance(out, pd.DataFrame):
        out = pd.DataFrame(out)
    return out.reset_index(drop=True)


def _pick_best_evolved_function(database: Any) -> Tuple[Any, float]:
    best_score = float("-inf")
    best_fn = None
    for i, sc in enumerate(database._best_score_per_island):
        fn = database._best_program_per_island[i]
        if fn is not None and sc > best_score:
            best_score = sc
            best_fn = fn
    return best_fn, best_score


def _normalize_openai_v1_base(base_url: str) -> str:
    b = base_url.strip().rstrip("/")
    if b.endswith("/v1"):
        return b
    return f"{b}/v1"


def _patch_llmfe_sampler_openai_compatible_base(sampler_mod: Any, base_v1: str) -> None:
    """
    Upstream ``LocalLLM._draw_samples_api`` uses ``HTTPSConnection(\"api.openai.com\")``.
    Replace it with HTTP ``POST {base_v1}/chat/completions`` (Ollama, vLLM, LiteLLM, etc.).
    """
    import requests as req

    def _patched_draw_samples_api(self: Any, prompt: str, config: Any) -> Collection[str]:
        from llmfe.sampler import _extract_body

        all_samples: List[str] = []
        full_prompt = "\n".join([self._instruction_prompt, prompt])
        chat_url = f"{base_v1}/chat/completions"
        key = os.environ.get("API_KEY", "ollama")
        for _ in range(self._samples_per_prompt):
            while True:
                try:
                    r = req.post(
                        chat_url,
                        json={
                            "max_tokens": 512,
                            "model": config.api_model,
                            "messages": [{"role": "user", "content": full_prompt}],
                        },
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {key}",
                        },
                        timeout=600,
                    )
                    r.raise_for_status()
                    data = r.json()
                    response = data["choices"][0]["message"]["content"]
                    if self._trim:
                        response = _extract_body(response, config)
                    all_samples.append(response)
                    break
                except Exception:
                    continue
        return all_samples

    sampler_mod.LocalLLM._draw_samples_api = _patched_draw_samples_api


def _build_modify_source(
    template_prog: Any, function_to_evolve: str, best_fn: Optional[Any]
) -> str:
    prog = copy.deepcopy(template_prog)
    if best_fn is not None:
        ev = prog.get_function(function_to_evolve)
        ev.body = best_fn.body
        if getattr(best_fn, "docstring", None):
            ev.docstring = best_fn.docstring
    mf = prog.get_function(function_to_evolve)
    return "import pandas as pd\nimport numpy as np\n\n" + str(mf)


def _run_llmfe_pipeline_once(
    llmfe_root: Path,
    specification: str,
    data_wrapped: dict,
    *,
    use_api: bool,
    api_model: str,
    max_sample_nums: int,
    log_dir: Optional[str],
    mock_llm_identity: bool,
    meta_data: Optional[Dict[str, Any]] = None,
    openai_base_url: Optional[str] = None,
) -> Tuple[Any, str, Any]:
    """
    Mirrors llmfe.pipeline.main setup, returns (template Program, function_to_evolve, database).
    Current working directory must be llmfe_root for the duration of this call.
    """
    from llmfe import buffer
    from llmfe import code_manipulation
    from llmfe import config as config_lib
    from llmfe import evaluator
    from llmfe import pipeline as llmfe_pipeline
    from llmfe import profile
    from llmfe import sampler

    if (
        openai_base_url
        and use_api
        and not mock_llm_identity
    ):
        _patch_llmfe_sampler_openai_compatible_base(
            sampler, _normalize_openai_v1_base(openai_base_url)
        )

    class _MockIdentityLLM(sampler.LLM):
        def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[str]:
            body = "    return df_input.copy()\n"
            return [body] * self._samples_per_prompt

    function_to_evolve, function_to_run = llmfe_pipeline._extract_function_names(
        specification
    )
    template = code_manipulation.text_to_program(specification)
    cfg = config_lib.Config(
        use_api=use_api,
        api_model=api_model,
    )
    md = dict(meta_data) if meta_data else {}
    database = buffer.ExperienceBuffer(
        cfg.experience_buffer, template, function_to_evolve, md
    )
    profiler = profile.Profiler(log_dir) if log_dir else None
    evaluators = [
        evaluator.Evaluator(
            database,
            template,
            function_to_evolve,
            function_to_run,
            data_wrapped,
            timeout_seconds=cfg.evaluate_timeout_seconds,
            sandbox_class=evaluator.LocalSandbox,
        )
        for _ in range(cfg.num_evaluators)
    ]
    initial = template.get_function(function_to_evolve).body
    evaluators[0].analyse(
        initial,
        island_id=None,
        version_generated=None,
        data_input=data_wrapped["data"]["inputs"],
        data_output=data_wrapped["data"]["outputs"],
        profiler=profiler,
    )
    llm_cls: type = _MockIdentityLLM if mock_llm_identity else sampler.LocalLLM
    samplers = [
        sampler.Sampler(
            database,
            evaluators,
            cfg.samples_per_prompt,
            meta_data=md,
            config=cfg,
            max_sample_nums=max_sample_nums,
            llm_class=llm_cls,
        )
        for _ in range(cfg.num_samplers)
    ]
    for s in samplers:
        s.sample(profiler=profiler)
    return template, function_to_evolve, database


def run_llmfe_fold(
    llmfe_root: Path,
    specification_text: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    *,
    use_api: bool,
    api_model: str,
    max_sample_nums: int,
    mock_llm_identity: bool,
    openai_base_url: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Encode train/test, run LLM-FE on train, apply best modify_features to encoded train/test.
    """
    X_tr_e, X_te_e = encode_features_train_test_no_leak(X_train, X_test)
    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)

    old_cwd = os.getcwd()
    root_s = str(llmfe_root.resolve())
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    try:
        os.chdir(llmfe_root)
        from utils import is_categorical  # noqa: PLC0415  # type: ignore[import-untyped]

        is_cat = [is_categorical(X_tr_e.iloc[:, i]) for i in range(X_tr_e.shape[1])]
        data_wrapped = {
            "data": {
                "inputs": X_tr_e,
                "outputs": y_enc,
                "is_cat": is_cat,
                "is_regression": False,
            }
        }
        with tempfile.TemporaryDirectory(prefix="llmfe_bench_log_") as td:
            template, evolve_name, database = _run_llmfe_pipeline_once(
                llmfe_root,
                specification_text,
                data_wrapped,
                use_api=use_api,
                api_model=api_model,
                max_sample_nums=max_sample_nums,
                log_dir=td,
                mock_llm_identity=mock_llm_identity,
                meta_data=None,
                openai_base_url=openai_base_url,
            )
        best_fn, _ = _pick_best_evolved_function(database)
        modify_src = _build_modify_source(template, evolve_name, best_fn)
        X_train_aug = _apply_modify_source(modify_src, X_tr_e)
        X_test_aug = _apply_modify_source(modify_src, X_te_e)
        X_train_aug, X_test_aug = align_augmented_feature_frames(
            X_train_aug, X_test_aug
        )
        return X_train_aug, X_test_aug
    finally:
        os.chdir(old_cwd)


def run_llmfe_fold_preencoded(
    llmfe_root: Path,
    specification_text: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    *,
    meta_data: Dict[str, Any],
    is_cat: List[bool],
    is_regression: bool,
    use_api: bool,
    api_model: str,
    max_sample_nums: int,
    mock_llm_identity: bool,
    openai_base_url: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    LLM-FE on already-encoded feature matrices (upstream ``main.py`` style). ``y_train`` must
    match what the sandbox ``evaluate`` expects (encoded ints for classification).
    """
    X_tr = X_train.reset_index(drop=True).copy()
    X_te = X_test.reset_index(drop=True).copy()
    y_tr = np.asarray(y_train)

    old_cwd = os.getcwd()
    root_s = str(llmfe_root.resolve())
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    try:
        os.chdir(llmfe_root)
        data_wrapped = {
            "data": {
                "inputs": X_tr,
                "outputs": y_tr,
                "is_cat": is_cat,
                "is_regression": is_regression,
            }
        }
        with tempfile.TemporaryDirectory(prefix="llmfe_bench_log_") as td:
            template, evolve_name, database = _run_llmfe_pipeline_once(
                llmfe_root,
                specification_text,
                data_wrapped,
                use_api=use_api,
                api_model=api_model,
                max_sample_nums=max_sample_nums,
                log_dir=td,
                mock_llm_identity=mock_llm_identity,
                meta_data=meta_data,
                openai_base_url=openai_base_url,
            )
        best_fn, _ = _pick_best_evolved_function(database)
        modify_src = _build_modify_source(template, evolve_name, best_fn)
        X_train_aug = _apply_modify_source(modify_src, X_tr)
        X_test_aug = _apply_modify_source(modify_src, X_te)
        X_train_aug, X_test_aug = align_augmented_feature_frames(
            X_train_aug, X_test_aug
        )
        return X_train_aug, X_test_aug
    finally:
        os.chdir(old_cwd)


def llmfe_repo_stratified_cv_both_classifiers(
    df_raw: pd.DataFrame,
    target_col: str,
    llmfe_root: Path,
    problem_name: str,
    specification_text: str,
    meta_data: Dict[str, Any],
    random_state: int,
    *,
    use_api: bool,
    api_model: str,
    max_sample_nums: int,
    mock_llm_identity: bool,
    classifier_n_jobs: Optional[int] = None,
    openai_base_url: Optional[str] = None,
) -> Tuple[MetricsTriple, MetricsTriple, float, str, str]:
    """
    5-fold stratified CV; feature matrix preprocessing matches ``main.py`` on the full frame
    before splitting. Regression tasks are skipped (see ``LLMFE_UPSTREAM_REGRESSION_NAMES``).
    """
    is_regression = problem_name in LLMFE_UPSTREAM_REGRESSION_NAMES
    if is_regression:
        return (
            (float("nan"), float("nan"), float("nan")),
            (float("nan"), float("nan"), float("nan")),
            float("nan"),
            "",
            "skipped: upstream regression task (binary AUC benchmark)",
        )

    X_full, y_full, is_cat = prepare_X_y_upstream_main_style(
        df_raw, target_col, is_regression=False
    )
    n_classes = len(np.unique(y_full))
    if n_classes != 2:
        return (
            (float("nan"), float("nan"), float("nan")),
            (float("nan"), float("nan"), float("nan")),
            float("nan"),
            "",
            f"skipped: need 2 classes for ROC-AUC (got {n_classes})",
        )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_rf: List[float] = []
    acc_rf: List[float] = []
    f1_rf: List[float] = []
    auc_xgb: List[float] = []
    acc_xgb: List[float] = []
    f1_xgb: List[float] = []
    n_feat_counts: List[int] = []
    fold_errs: List[str] = []
    last_err = ""

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full)):
        X_train = X_full.iloc[train_idx]
        X_test = X_full.iloc[test_idx]
        y_train = y_full[train_idx]
        y_test = y_full[test_idx]

        try:
            X_train_aug, X_test_aug = run_llmfe_fold_preencoded(
                llmfe_root,
                specification_text,
                X_train,
                X_test,
                y_train,
                meta_data=meta_data,
                is_cat=is_cat,
                is_regression=False,
                use_api=use_api,
                api_model=api_model,
                max_sample_nums=max_sample_nums,
                mock_llm_identity=mock_llm_identity,
                openai_base_url=openai_base_url,
            )
        except Exception as e:
            last_err = f"fold {fold_idx} llmfe: {e!r}"
            fold_errs.append(last_err)
            Logger.Warn(f"LLM-FE repo fold {fold_idx} failed ({problem_name}): {e}")
            continue

        train_df = X_train_aug.copy()
        train_df[target_col] = y_train
        test_df = X_test_aug.copy()
        test_df[target_col] = y_test

        train_df = dataframe_for_classifier_factory(train_df)
        test_df = dataframe_for_classifier_factory(test_df)

        train_df, test_df = demote_float_categories_for_xgboost(
            train_df, test_df, target_col
        )
        train_df = ensure_target_last(train_df, target_col)
        test_df = ensure_target_last(test_df, target_col)
        n_feat_counts.append(train_df.shape[1] - 1)

        for clf_name, auc_l, acc_l, f1_l in (
            ("RandomForest", auc_rf, acc_rf, f1_rf),
            ("XGBoost", auc_xgb, acc_xgb, f1_xgb),
        ):
            try:
                clf = ClassifierFactory.create(clf_name, n_jobs=classifier_n_jobs)
                clf.buildClassifier(train_df)
                info = clf.evaluateClassifier(test_df)
                auc_l.append(info.get_roc_auc_score())
                acc_l.append(info.get_accuracy_score())
                f1_l.append(info.get_f1_score())
            except Exception as e:
                last_err = f"fold {fold_idx} {clf_name}: {e!r}"
                fold_errs.append(last_err)
                Logger.Warn(f"{clf_name} after LLM-FE fold {fold_idx}: {e}")
                auc_l.append(float("nan"))
                acc_l.append(float("nan"))
                f1_l.append(float("nan"))

    def _mean_triple(a: List[float], b: List[float], c: List[float]) -> MetricsTriple:
        if not a or all(np.isnan(x) for x in a):
            return (float("nan"), float("nan"), float("nan"))
        return (float(np.nanmean(a)), float(np.nanmean(b)), float(np.nanmean(c)))

    err_summary = "; ".join(fold_errs) if fold_errs else ""

    if not n_feat_counts:
        nan = (float("nan"), float("nan"), float("nan"))
        return nan, nan, float("nan"), err_summary, last_err or "all folds failed"

    return (
        _mean_triple(auc_rf, acc_rf, f1_rf),
        _mean_triple(auc_xgb, acc_xgb, f1_xgb),
        float(np.mean(n_feat_counts)),
        err_summary,
        "",
    )


def llmfe_stratified_cv_both_classifiers(
    df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    llmfe_root: Path,
    specification_text: str,
    random_state: int,
    *,
    use_api: bool,
    api_model: str,
    max_sample_nums: int,
    mock_llm_identity: bool,
    classifier_n_jobs: Optional[int] = None,
    openai_base_url: Optional[str] = None,
) -> Tuple[MetricsTriple, MetricsTriple, float, str, str]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_rf: List[float] = []
    acc_rf: List[float] = []
    f1_rf: List[float] = []
    auc_xgb: List[float] = []
    acc_xgb: List[float] = []
    f1_xgb: List[float] = []
    n_feat_counts: List[int] = []
    fold_errs: List[str] = []
    last_err = ""

    selected = feature_columns + [target_column]
    subset = df[selected].copy()

    for fold_idx, (train_idx, test_idx) in enumerate(
        skf.split(subset, subset[target_column])
    ):
        X_train = subset.iloc[train_idx][feature_columns].copy()
        X_test = subset.iloc[test_idx][feature_columns].copy()
        y_train = subset.iloc[train_idx][target_column]
        y_test = subset.iloc[test_idx][target_column]

        try:
            X_train_aug, X_test_aug = run_llmfe_fold(
                llmfe_root,
                specification_text,
                X_train,
                X_test,
                y_train,
                use_api=use_api,
                api_model=api_model,
                max_sample_nums=max_sample_nums,
                mock_llm_identity=mock_llm_identity,
                openai_base_url=openai_base_url,
            )
        except Exception as e:
            last_err = f"fold {fold_idx} llmfe: {e!r}"
            fold_errs.append(last_err)
            Logger.Warn(f"LLM-FE fold {fold_idx} failed: {e}")
            continue

        train_df = X_train_aug.copy()
        train_df[target_column] = y_train.reset_index(drop=True).values
        test_df = X_test_aug.copy()
        test_df[target_column] = y_test.reset_index(drop=True).values

        train_df = dataframe_for_classifier_factory(train_df)
        test_df = dataframe_for_classifier_factory(test_df)

        train_df, test_df = demote_float_categories_for_xgboost(
            train_df, test_df, target_column
        )
        train_df = ensure_target_last(train_df, target_column)
        test_df = ensure_target_last(test_df, target_column)
        n_feat_counts.append(train_df.shape[1] - 1)

        for clf_name, auc_l, acc_l, f1_l in (
            ("RandomForest", auc_rf, acc_rf, f1_rf),
            ("XGBoost", auc_xgb, acc_xgb, f1_xgb),
        ):
            try:
                clf = ClassifierFactory.create(clf_name, n_jobs=classifier_n_jobs)
                clf.buildClassifier(train_df)
                info = clf.evaluateClassifier(test_df)
                auc_l.append(info.get_roc_auc_score())
                acc_l.append(info.get_accuracy_score())
                f1_l.append(info.get_f1_score())
            except Exception as e:
                last_err = f"fold {fold_idx} {clf_name}: {e!r}"
                fold_errs.append(last_err)
                Logger.Warn(f"{clf_name} after LLM-FE fold {fold_idx}: {e}")
                auc_l.append(float("nan"))
                acc_l.append(float("nan"))
                f1_l.append(float("nan"))

    def _mean_triple(a: List[float], b: List[float], c: List[float]) -> MetricsTriple:
        if not a or all(np.isnan(x) for x in a):
            return (float("nan"), float("nan"), float("nan"))
        return (float(np.nanmean(a)), float(np.nanmean(b)), float(np.nanmean(c)))

    err_summary = "; ".join(fold_errs) if fold_errs else ""

    if not n_feat_counts:
        nan = (float("nan"), float("nan"), float("nan"))
        return nan, nan, float("nan"), err_summary, last_err or "all folds failed"

    return (
        _mean_triple(auc_rf, acc_rf, f1_rf),
        _mean_triple(auc_xgb, acc_xgb, f1_xgb),
        float(np.mean(n_feat_counts)),
        err_summary,
        "",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-FE vs baseline benchmark (AnalyzePklAuc-style)."
    )
    parser.add_argument(
        "--data-source",
        choices=("kfold", "llmfe-repo"),
        default="kfold",
        help="kfold: ExploreKit fold lists (default). llmfe-repo: CSV + metadata under LLM-FE clone.",
    )
    parser.add_argument(
        "--llmfe-data-dir",
        type=Path,
        default=None,
        help="With --data-source llmfe-repo: directory of *.csv (default: <llmfe-root>/data).",
    )
    parser.add_argument(
        "--kfold-dir",
        default="scripts/kfolds/82_datasets",
        help="Directory relative to RL/ containing fold_1_train.txt and fold_1_test.txt",
    )
    parser.add_argument(
        "--output",
        default="RL/other_work/llmfe/llmfe_benchmark_results.csv",
        help="Output CSV path (relative to cwd or absolute)",
    )
    parser.add_argument(
        "--llmfe-root",
        type=Path,
        default=None,
        help="Path to cloned LLMFE repository root (default: ./vendor/LLMFE next to this script)",
    )
    parser.add_argument(
        "--spec-file",
        type=Path,
        default=None,
        help="Force this specification for all datasets. Default: per-dataset "
        "vendor/LLMFE/specs/specification_<name>.txt when using --data-source llmfe-repo, else "
        "specification_generic_classification.txt next to this script.",
    )
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="If set, only these dataset names (must appear in the fold lists after loading)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Use OpenAI HTTP API (requires API_KEY env var, per upstream LocalLLM)",
    )
    parser.add_argument("--api-model", type=str, default="gpt-3.5-turbo")
    parser.add_argument(
        "--openai-base-url",
        type=str,
        default=None,
        help="OpenAI-compatible API base for chat completions, e.g. "
        "http://132.72.180.71:9987/v1 (Ollama). Implies HTTP POST to "
        "{base}/chat/completions. Use with --use-api; set --api-model to the Ollama model name.",
    )
    parser.add_argument(
        "--max-llm-samples",
        type=int,
        default=100,
        help="LLMFE max_sample_nums; evolution stops after ~floor(N/5) global samples (upstream)",
    )
    parser.add_argument(
        "--mock-llm-identity",
        action="store_true",
        help="Do not call the LLM; submit identity modify_features bodies only (smoke test).",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Skip LLM-FE; write baseline metrics only (no vendor clone needed).",
    )
    args = parser.parse_args()

    rl = _rl_root()
    repo = _repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    llmfe_root = (
        args.llmfe_root.expanduser().resolve()
        if args.llmfe_root is not None
        else default_llmfe_root().resolve()
    )
    generic_spec_path = (_bench_dir() / "specification_generic_classification.txt").resolve()
    forced_spec_text: Optional[str] = None
    if args.spec_file is not None:
        sp = args.spec_file.expanduser().resolve()
        if not sp.is_file():
            Logger.Error(f"Spec file not found: {sp}")
            sys.exit(1)
        forced_spec_text = sp.read_text(encoding="utf-8")

    llmfe_data_dir = (
        args.llmfe_data_dir.expanduser().resolve()
        if args.llmfe_data_dir is not None
        else (llmfe_root / "data").resolve()
    )

    original_datasets: Optional[Dict[str, Dataset]] = None
    if args.data_source == "kfold":
        Logger.Log(f"Loading datasets from RL={rl}, kfold subdir={args.kfold_dir!r}")
        try:
            original_datasets = load_original_datasets_from_kfold(rl, args.kfold_dir)
        except FileNotFoundError as e:
            Logger.Error(str(e))
            sys.exit(1)
        names = sorted(original_datasets.keys())
    else:
        try:
            names = list_llmfe_repo_problem_names(llmfe_data_dir)
        except FileNotFoundError as e:
            Logger.Error(str(e))
            sys.exit(1)
        Logger.Log(
            f"Data source llmfe-repo: dir={llmfe_data_dir!r}, {len(names)} CSV problem(s)"
        )

    if not args.baseline_only:
        if not llmfe_root.is_dir():
            Logger.Error(
                f"LLM-FE root not found: {llmfe_root}. Clone "
                f"https://github.com/nikhilsab/LLMFE into RL/other_work/llmfe/vendor/LLMFE "
                f"or pass --llmfe-root."
            )
            sys.exit(1)
        if forced_spec_text is None and not generic_spec_path.is_file():
            Logger.Error(f"Missing fallback generic spec: {generic_spec_path}")
            sys.exit(1)
        if not args.mock_llm_identity and not args.use_api:
            Logger.Error(
                "LLM-FE upstream LocalLLM (use_api=False) blocks on http://127.0.0.1:5000. "
                "Pass --use-api with API_KEY set, or --mock-llm-identity for a no-LLM smoke run."
            )
            sys.exit(1)
        if (
            args.use_api
            and not os.environ.get("API_KEY")
            and not args.openai_base_url
        ):
            Logger.Error(
                "--use-api requires API_KEY for real OpenAI, or pass "
                "--openai-base-url for a local OpenAI-compatible server (Ollama: API_KEY optional)."
            )
            sys.exit(1)

    if args.openai_base_url:
        Logger.Log(
            f"Using OpenAI-compatible chat at "
            f"{_normalize_openai_v1_base(args.openai_base_url)}/chat/completions "
            f"with model={args.api_model!r}"
        )

    kfold_specification_text = ""
    if args.data_source == "kfold" and not args.baseline_only:
        kfold_specification_text = (
            forced_spec_text
            if forced_spec_text is not None
            else generic_spec_path.read_text(encoding="utf-8")
        )

    if args.datasets:
        want = {n.casefold(): n for n in args.datasets}
        names = [n for n in names if n.casefold() in want]
        missing = set(want.keys()) - {n.casefold() for n in names}
        if missing:
            Logger.Warn(
                f"Requested dataset names not found: {sorted(missing)}"
            )
    if args.max_datasets is not None:
        names = names[: args.max_datasets]

    rows: List[dict] = []

    for name in names:
        if args.data_source == "kfold":
            assert original_datasets is not None
            ds = original_datasets[name]
            target = ds.targetClass
            features = ds.getAllColumnsName(False)

            n_classes = ds.getNumOfClasses()
            if n_classes != 2:
                Logger.Warn(
                    f"Skipping {name}: need binary classification for ROC-AUC parity "
                    f"(got {n_classes} classes)"
                )
                continue

            df = dataframe_for_classifier_factory(ds.df.copy())
            try:
                assert_no_nulls(
                    df[features + [target]],
                    f"dataset {name}: loaded features and target",
                )
            except AssertionError as e:
                Logger.Warn(str(e))
                continue

            Logger.Log(
                f"Dataset {name}: rows={len(df)} features={len(features)} target={target!r}"
            )

            brf = stratified_cv_metrics(
                df, features, target, "RandomForest", args.random_state
            )
            bxgb = stratified_cv_metrics(
                df, features, target, "XGBoost", args.random_state
            )

            if args.baseline_only:
                lrf = lxb = (float("nan"), float("nan"), float("nan"))
                nfeat_l = float("nan")
                fold_errs = ""
                err_tail = ""
                spec_used = ""
                n_meta_keys = ""
            else:
                max_n = max(5, int(args.max_llm_samples))
                lrf, lxb, nfeat_l, fold_errs, err_tail = (
                    llmfe_stratified_cv_both_classifiers(
                        df,
                        features,
                        target,
                        llmfe_root,
                        kfold_specification_text,
                        args.random_state,
                        use_api=args.use_api,
                        api_model=args.api_model,
                        max_sample_nums=max_n,
                        mock_llm_identity=args.mock_llm_identity,
                        openai_base_url=args.openai_base_url,
                    )
                )
                spec_used = (
                    str(args.spec_file.resolve())
                    if args.spec_file is not None
                    else str(generic_spec_path)
                )
                n_meta_keys = 0

            rows.append(
                {
                    "data_source": args.data_source,
                    "dataset_name": name,
                    "n_rows": len(df),
                    "n_original_features": len(features),
                    "baseline_rf_auc": brf[0],
                    "baseline_rf_accuracy": brf[1],
                    "baseline_rf_f1": brf[2],
                    "baseline_xgb_auc": bxgb[0],
                    "baseline_xgb_accuracy": bxgb[1],
                    "baseline_xgb_f1": bxgb[2],
                    "llmfe_rf_auc": lrf[0],
                    "llmfe_rf_accuracy": lrf[1],
                    "llmfe_rf_f1": lrf[2],
                    "llmfe_xgb_auc": lxb[0],
                    "llmfe_xgb_accuracy": lxb[1],
                    "llmfe_xgb_f1": lxb[2],
                    "llmfe_mean_n_features": nfeat_l,
                    "llmfe_fold_errors": fold_errs,
                    "llmfe_error": err_tail,
                    "llmfe_spec_path": spec_used,
                    "llmfe_metadata_json_keys": n_meta_keys,
                }
            )
        else:
            problem_name = name
            if problem_name in LLMFE_UPSTREAM_REGRESSION_NAMES:
                Logger.Warn(
                    f"Skipping {problem_name}: upstream regression task (not evaluated as binary AUC)"
                )
                continue

            csv_path = llmfe_data_dir / f"{problem_name}.csv"
            if not csv_path.is_file():
                Logger.Warn(f"Missing CSV for problem {problem_name!r}: {csv_path}")
                continue

            df_raw = sanitize_dataframe_column_names(pd.read_csv(csv_path))
            target_col = df_raw.columns[-1]
            feature_cols = [c for c in df_raw.columns if c != target_col]
            _n_before = len(df_raw)
            df_raw = df_raw.dropna(
                subset=feature_cols + [target_col], how="any"
            ).reset_index(drop=True)
            if _n_before > len(df_raw):
                Logger.Warn(
                    f"{problem_name}: dropped {_n_before - len(df_raw)} row(s) with null "
                    f"values in features or target"
                )
            if len(df_raw) == 0:
                Logger.Warn(
                    f"Skipping {problem_name}: no rows left after dropping null values"
                )
                continue

            df = dataframe_for_classifier_factory(df_raw.copy())
            if (
                df[target_col].dtype == object
                or pd.api.types.is_string_dtype(df[target_col])
                or isinstance(df[target_col].dtype, pd.CategoricalDtype)
            ):
                df[target_col] = LabelEncoder().fit_transform(
                    df[target_col].astype(str)
                )
            n_classes = int(df[target_col].nunique())
            if n_classes != 2:
                Logger.Warn(
                    f"Skipping {problem_name}: need binary classification for ROC-AUC "
                    f"(got {n_classes} classes)"
                )
                continue

            try:
                assert_no_nulls(
                    df[feature_cols + [target_col]],
                    f"dataset {problem_name}: raw CSV features and target",
                )
            except AssertionError as e:
                Logger.Warn(str(e))
                continue

            Logger.Log(
                f"Dataset {problem_name}: rows={len(df)} features={len(feature_cols)} "
                f"target={target_col!r} (llmfe-repo)"
            )

            brf = stratified_cv_metrics(
                df, feature_cols, target_col, "RandomForest", args.random_state
            )
            bxgb = stratified_cv_metrics(
                df, feature_cols, target_col, "XGBoost", args.random_state
            )

            meta_data = sanitize_llmfe_metadata_keys(
                load_llmfe_repo_metadata_json(llmfe_data_dir, problem_name)
            )

            if args.baseline_only:
                lrf = lxb = (float("nan"), float("nan"), float("nan"))
                nfeat_l = float("nan")
                fold_errs = ""
                err_tail = ""
                spec_used = ""
            else:
                if forced_spec_text is not None:
                    spec_text = forced_spec_text
                    spec_used = str(args.spec_file)
                else:
                    upstream_spec = resolve_llmfe_upstream_spec_path(
                        llmfe_root, problem_name
                    )
                    if upstream_spec is not None:
                        spec_text = upstream_spec.read_text(encoding="utf-8")
                        spec_used = str(upstream_spec)
                    else:
                        spec_text = generic_spec_path.read_text(encoding="utf-8")
                        spec_used = str(generic_spec_path)
                        Logger.Warn(
                            f"{problem_name}: no vendor specs/specification_{problem_name}.txt; "
                            f"using generic spec"
                        )

                max_n = max(5, int(args.max_llm_samples))
                lrf, lxb, nfeat_l, fold_errs, err_tail = (
                    llmfe_repo_stratified_cv_both_classifiers(
                        df_raw,
                        target_col,
                        llmfe_root,
                        problem_name,
                        spec_text,
                        meta_data,
                        args.random_state,
                        use_api=args.use_api,
                        api_model=args.api_model,
                        max_sample_nums=max_n,
                        mock_llm_identity=args.mock_llm_identity,
                        openai_base_url=args.openai_base_url,
                    )
                )

            rows.append(
                {
                    "data_source": args.data_source,
                    "dataset_name": problem_name,
                    "n_rows": len(df),
                    "n_original_features": len(feature_cols),
                    "baseline_rf_auc": brf[0],
                    "baseline_rf_accuracy": brf[1],
                    "baseline_rf_f1": brf[2],
                    "baseline_xgb_auc": bxgb[0],
                    "baseline_xgb_accuracy": bxgb[1],
                    "baseline_xgb_f1": bxgb[2],
                    "llmfe_rf_auc": lrf[0],
                    "llmfe_rf_accuracy": lrf[1],
                    "llmfe_rf_f1": lrf[2],
                    "llmfe_xgb_auc": lxb[0],
                    "llmfe_xgb_accuracy": lxb[1],
                    "llmfe_xgb_f1": lxb[2],
                    "llmfe_mean_n_features": nfeat_l,
                    "llmfe_fold_errors": fold_errs,
                    "llmfe_error": err_tail,
                    "llmfe_spec_path": spec_used,
                    "llmfe_metadata_json_keys": len(meta_data),
                }
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(out, index=False)
    Logger.Log(f"Wrote {len(result_df)} rows to {out.resolve()}")


if __name__ == "__main__":
    main()
