import json
import os
import random
import string
import resource
from collections import OrderedDict
from datetime import datetime
from os.path import isfile, join
from pathlib import Path
from typing import Optional, NamedTuple, TypeVar, Type

import numpy as np
import torch

from Properties import Properties


def get_process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, max_rss_mb) for this process. Uses /proc on Linux, else resource."""
    current_kb = 0.0
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    current_kb = float(line.split()[1])
                    break
    except (FileNotFoundError, ValueError):
        pass
    try:
        max_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if os.name != "posix" or max_kb == 0:
            max_kb = current_kb
    except Exception:
        max_kb = current_kb
    return current_kb / 1024.0, max_kb / 1024.0


def format_process_ram_status() -> str:
    """Human-readable RAM status string for logging during training."""
    cur_mb, max_mb = get_process_memory_mb()
    return f"RAM: {cur_mb:.0f} MB (max {max_mb:.0f} MB)"

from Data.Dataset import Dataset
from Utils.Loader import Loader
from Utils.Logger import Logger

model_weights_checkpoint = NamedTuple(
    "model_weights_checkpoint",
    [("model_dict", dict), ("optimizer_dict", dict)]
)

model_checkpoint = NamedTuple(
    'model_checkpoint',
    [('model', dict), ('optimizer', dict), ('epoch', int), ('epsilon_decay', float), ('finished', bool),
     ('episode_number', list[int]), ('rewards', list[float]), ('losses', list[float])]
)

global_checkpoint = NamedTuple(
    'global_checkpoint',
    [('finished', bool), ('logs_folder', str)]
)

def seed_torch(seed):
    torch.manual_seed(seed)
    # torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.enabled:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_rl_device() -> torch.device:
    """Resolve RL training device from ``EKPY_DEVICE`` (cpu|cuda). Defaults to cpu."""
    env_device = os.environ.get('EKPY_DEVICE', 'cpu').lower()
    if env_device == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda')
        print('WARNING: EKPY_DEVICE=cuda but CUDA is not available; using cpu')
    return torch.device('cpu')


def get_real_cpu_count() -> int:
    """CPUs this process may use (respects Slurm/cgroup affinity), not machine total."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError):
        return os.cpu_count() or 1


def try_compile_module(module: torch.nn.Module, name: str) -> torch.nn.Module:
    try:
        compiled = torch.compile(module, mode='default')
        print(f'torch.compile succeeded for {name}')
        return compiled
    except Exception as e:
        print(f'torch.compile failed for {name}: {e}')
        return module


def compile_rl_modules(inner_agent, outer_env_agent, outer_model_type: str) -> None:
    inner_agent.Q = try_compile_module(inner_agent.Q, 'inner.Q')
    inner_agent.Q_target = try_compile_module(inner_agent.Q_target, 'inner.Q_target')

    policy = outer_env_agent.model.policy
    if outer_model_type == 'DQN':
        outer_env_agent.model.policy = try_compile_module(policy, 'outer.DQN.policy')
    elif outer_model_type == 'PPO':
        policy.value_net = try_compile_module(policy.value_net, 'outer.PPO.value_net')
        policy.action_net = try_compile_module(policy.action_net, 'outer.PPO.action_net')
        policy.mlp_extractor.value_net = try_compile_module(
            policy.mlp_extractor.value_net, 'outer.PPO.mlp_extractor.value_net')
        policy.mlp_extractor.policy_net = try_compile_module(
            policy.mlp_extractor.policy_net, 'outer.PPO.mlp_extractor.policy_net')
    else:
        raise ValueError(f'Invalid outer agent model type: {outer_model_type}')


def configure_classifier_n_jobs() -> None:
    if Properties.classifierNJobs is not None:
        return
    Properties.classifierNJobs = get_real_cpu_count()


def save_model(model: torch.nn.Module, path: str):
    torch.save(model.state_dict(), path)

T = TypeVar("T")
def deserialize_obj_if_exists(path: str, cls: Type[T], device) -> Optional[T]:
    """Deserializes into an object and ensures it is an instance of T."""
    if not isfile(path):
        return None
    try:
        obj = torch.load(path, map_location=device, weights_only=False)
        # if isinstance(obj, cls):
        return obj
        # else:
        #     return None
    except (json.JSONDecodeError, TypeError) as e:
        print(f"Deserialization error: {e}")
        return None
    except EOFError as e:
        print(f"Checkpoint file empty or truncated (corrupt): {path!r}. Starting without loading. ({e})")
        return None

def serialize_obj(path: str, obj: T):
    torch.save(obj, path)

def load_model_if_path_exists(path: str, device) -> Optional:
    if not isfile(path):
        return None
    try:
        dict_state = torch.load(path, map_location=device)
        if isinstance(dict_state, OrderedDict):
            return dict_state
    finally:
        pass
    return None

def save_checkpoint(checkpoint: model_checkpoint, file_path: str):
    checkpoint_dict = checkpoint._asdict()
    # checkpoint_dict = {
    #     'epoch': checkpoint.epoch,
    #     'model_state_dict': checkpoint.model,
    #     'optimizer_state_dict': checkpoint.optimizer,
    #     'epsilon_decay': checkpoint.epsilon_decay,
    #     'finished': checkpoint.finished,
    # }
    torch.save(checkpoint_dict, file_path)

def load_checkpoint(file_path: str, device) -> Optional[model_checkpoint]:
    obj = deserialize_obj_if_exists(file_path, model_checkpoint, device)
    if isinstance(obj, model_checkpoint):
        return obj
    elif isinstance(obj, dict):
        return model_checkpoint(**obj)
    else:
        return None
    # if not isfile(file_path):
    #     return None
    # try:
    #     dict_state = torch.load(file_path, map_location=device)
    #     return model_checkpoint(**dict_state)
    # except:
    #     return None

def save_global_checkpoint(global_checkpoint: global_checkpoint, checkpoint_filepath: str):
    checkpoint_dict = global_checkpoint._asdict()
    with open(checkpoint_filepath, 'w') as f:
        json.dump(checkpoint_dict, f)

def load_global_checkpoint(checkpoint_filepath: str) -> global_checkpoint:
    if not isfile(checkpoint_filepath):
        return global_checkpoint(finished=False, logs_folder='')

    with open(checkpoint_filepath, 'r') as f:
        checkpoint = json.load(f)
    return global_checkpoint(**checkpoint)

def create_new_log_folder_name_or_get_current(global_checkpoint_filepath: str) -> str:
    global_cp = load_global_checkpoint(global_checkpoint_filepath)

    if global_cp is not None:
        if (not global_cp.finished) and (global_cp.logs_folder != ''):
            return global_cp.logs_folder

    log_folder_name = get_new_log_folder_name()
    global_cp = global_checkpoint(finished=False, logs_folder=log_folder_name)
    save_global_checkpoint(global_cp, global_checkpoint_filepath)
    return log_folder_name

def get_new_log_folder_name(short_guid: Optional[str] = None) -> str:
    if short_guid is not None and len(short_guid) > 0:
        return f'log_{datetime.now().strftime("%Y%m%d")}_{short_guid}'
    else:
        return f'log_{datetime.now().strftime("%Y%m%d")}_{_create_short_guid()}'

def _create_short_guid() -> str:
    alphabet = string.ascii_lowercase + string.digits
    short_guid = ''.join(random.choices(alphabet, k=8))
    return short_guid

def get_guid_from_log_folder(folder_name: str) -> str:
    normalized = folder_name.rstrip("/\\")
    base = os.path.basename(normalized)
    if base.startswith("log_") and "_" in base:
        return base.rsplit("_", 1)[-1]
    if len(normalized) >= 8:
        return normalized[-8:]
    return "unknown"

def append_text_to_file(text: str, filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'a') as f:
        f.write(text + '\n')

def get_latest_trained_models(weights_folder: str, include_cpu: bool, include_gpu: bool) -> (Optional[str], Optional[str]):
    directory = Path(weights_folder)
    outer_agent_models: list[Path] = []
    inner_agent_models: list[Path] = []
    for item in directory.iterdir():
        if not item.is_file() or 'checkpoint' in item.name.casefold() or not item.name.endswith('.pth'):
            continue
        if include_cpu and 'cpu' in item.name:
            if 'outer' in item.name.casefold():
                outer_agent_models.append(item)
            elif 'inner' in item.name.casefold():
                inner_agent_models.append(item)
        if include_gpu and 'cuda' in item.name:
            if 'outer' in item.name.casefold():
                outer_agent_models.append(item)
            elif 'inner' in item.name.casefold():
                inner_agent_models.append(item)

    outer_agent_models = sorted(outer_agent_models, key=lambda path: path.stat().st_mtime, reverse=True)
    inner_agent_models = sorted(inner_agent_models, key=lambda path: path.stat().st_mtime, reverse=True)

    # outer_agent_model = load_checkpoint(outer_agent_models[0], device=device)
    # inner_agent_model = load_checkpoint(inner_agent_models[0], device=device)
    #
    # if outer_agent_model is None or inner_agent_model is None:
    #     raise Exception('Could not load one of the model')

    return (outer_agent_models[0].as_posix() if len(outer_agent_models) > 0 else None,
            inner_agent_models[0].as_posix() if len(inner_agent_models) > 0 else None)


class SimpleMovingAverage:
    def __init__(self, window_size: int):
        self.sma = np.zeros(window_size, dtype=np.float32)
        self.ma_running_index = 0

    def add_and_get_moving_average(self, new_value: float) -> float:
        if not (np.isnan(new_value) or np.isinf(new_value)):
            self.sma[self.ma_running_index % self.sma.shape[0]] = new_value
            self.ma_running_index += 1
        mean = np.mean(self.sma[:min(self.ma_running_index, self.sma.shape[0])])
        return mean

    def add_value(self, new_value: float):
        if not (np.isnan(new_value) or np.isinf(new_value)):
            self.sma[self.ma_running_index % self.sma.shape[0]] = new_value
            self.ma_running_index += 1

    def get_moving_average(self) -> float:
        mean = np.mean(self.sma[:min(self.ma_running_index, self.sma.shape[0])])
        return mean