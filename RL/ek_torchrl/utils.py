"""
Utility functions for TorchRL agents.

This module provides checkpoint management, logging utilities,
and other helper functions for the TorchRL implementation.
"""

import os
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, NamedTuple
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn as nn
from torchrl.record import CSVLogger, TensorboardLogger, WandbLogger


@dataclass
class ModelCheckpoint:
    """Training progress only (no network weights). Weights live in a separate file."""
    epoch: int
    epsilon: float
    finished: bool
    episode_numbers: list
    episode_rewards: list
    episode_losses: list


@dataclass
class ModelWeightsCheckpoint:
    """Network and optimizer state (separate from progress checkpoint)."""
    model_state_dict: Dict[str, Any]
    optimizer_state_dict: Dict[str, Any]


class RunningMeanStd:
    """Online mean/variance for observation z-score normalization (Welford)."""

    def __init__(self, shape: tuple = (), epsilon: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        batch_mean = np.mean(x, axis=0) if x.ndim > 1 else x
        batch_var = np.var(x, axis=0) if x.ndim > 1 else 0.0
        batch_count = x.shape[0] if x.ndim > 1 else 1

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m2 / total_count
        self.count = total_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        std = np.sqrt(self.var + 1e-8)
        return (x - self.mean) / std

    def state_dict(self) -> Dict[str, Any]:
        return {"mean": self.mean, "var": self.var, "count": float(self.count)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


def save_obs_scaler(scaler: RunningMeanStd, filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    torch.save(scaler.state_dict(), filepath)


def load_obs_scaler(filepath: str, shape: tuple = ()) -> Optional[RunningMeanStd]:
    if not os.path.exists(filepath):
        return None
    try:
        state = torch.load(filepath, map_location="cpu", weights_only=False)
        scaler = RunningMeanStd(shape=shape)
        scaler.load_state_dict(state)
        return scaler
    except Exception as e:
        print(f"Error loading observation scaler: {e}")
        return None


class SimpleMovingAverage:
    """Simple moving average calculator for tracking metrics."""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.values = []
        self.sum = 0.0
    
    def add_value(self, value: float):
        """Add a new value to the moving average."""
        self.values.append(value)
        self.sum += value
        
        if len(self.values) > self.window_size:
            self.sum -= self.values.pop(0)
    
    def add_and_get_moving_average(self, value: float) -> float:
        """Add a value and return the current moving average."""
        self.add_value(value)
        return self.get_moving_average()
    
    def get_moving_average(self) -> float:
        """Get the current moving average."""
        if len(self.values) == 0:
            return 0.0
        return self.sum / len(self.values)
    
    def __len__(self):
        return len(self.values)


def episode_list_to_tensor(
    values: list,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Stack episode step arrays into one tensor (avoids slow list-of-ndarrays conversion)."""
    if not values:
        return torch.empty(0, dtype=dtype, device=device)
    return torch.as_tensor(np.stack(values, axis=0), dtype=dtype, device=device)


def seed_torch(seed: int):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.backends.cudnn.enabled:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def save_checkpoint(checkpoint: ModelCheckpoint, filepath: str):
    """Save training progress to disk (no network weights)."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    torch.save(checkpoint.__dict__, filepath)


def load_checkpoint(filepath: str, device: torch.device) -> Optional[ModelCheckpoint]:
    """Load training progress from disk (weights must be in a separate file)."""
    if not os.path.exists(filepath):
        print(f"Checkpoint file not found: {filepath}")
        return None

    try:
        data = torch.load(filepath, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return None

    if not isinstance(data, dict):
        print(f"Error loading checkpoint: unexpected type {type(data)} in {filepath}")
        return None

    progress_keys = {f.name for f in fields(ModelCheckpoint)}
    progress_data = {key: data[key] for key in progress_keys if key in data}
    try:
        return ModelCheckpoint(**progress_data)
    except (TypeError, ValueError) as e:
        print(f"Error loading checkpoint: {e}")
        return None


def save_training_weights(model: nn.Module, optimizer: torch.optim.Optimizer, filepath: str):
    """Save network and optimizer state to a separate weights file."""
    bundle = ModelWeightsCheckpoint(
        model_state_dict=model.state_dict(),
        optimizer_state_dict=optimizer.state_dict(),
    )
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    torch.save(bundle.__dict__, filepath)


def load_training_weights(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    filepath: str,
    device: torch.device,
) -> bool:
    """Load network (+ optimizer when present) from a weights file."""
    if not os.path.exists(filepath):
        return False

    try:
        data = torch.load(filepath, map_location=device, weights_only=False)
    except Exception as e:
        print(f"Error loading training weights: {e}")
        return False

    if isinstance(data, ModelWeightsCheckpoint):
        data = data.__dict__

    if isinstance(data, dict) and data.get("model_state_dict") is not None:
        model.load_state_dict(data["model_state_dict"])
        opt_sd = data.get("optimizer_state_dict")
        if opt_sd:
            optimizer.load_state_dict(opt_sd)
        return True

    # Plain state_dict (e.g. best_lodo.pth): model only
    if isinstance(data, dict):
        try:
            model.load_state_dict(data)
            return True
        except Exception as e:
            print(f"Error loading model weights: {e}")
            return False

    print(f"Error loading training weights: unexpected type {type(data)} in {filepath}")
    return False


def save_model_weights(model: nn.Module, filepath: str):
    """Save model state_dict only (e.g. LODO best weights)."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    torch.save(model.state_dict(), filepath)


def load_model_weights(model: nn.Module, filepath: str, device: torch.device) -> bool:
    """Load model state_dict only."""
    if not os.path.exists(filepath):
        return False

    try:
        state_dict = torch.load(filepath, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        return True
    except Exception:
        try:
            state_dict = torch.load(filepath, map_location=device, weights_only=False)
            model.load_state_dict(state_dict)
            return True
        except Exception as e:
            print(f"Error loading model weights: {e}")
            return False


def get_guid_from_log_folder(log_folder: str) -> str:
    """Extract short GUID from log folder path (format: log_YYYYMMDD_<guid>)."""
    # Trailing slash makes os.path.basename return '' — always strip first.
    normalized = log_folder.rstrip("/\\")
    base = os.path.basename(normalized)
    if base.startswith("log_") and "_" in base:
        return base.rsplit("_", 1)[-1]
    if len(normalized) >= 8:
        return normalized[-8:]
    return "unknown"


def create_logger(
    log_type: str,
    log_dir: str,
    exp_name: str,
    **kwargs
):
    """
    Create a logger for training metrics.
    
    Args:
        log_type: Type of logger ('csv', 'tensorboard', 'wandb')
        log_dir: Directory for log files
        exp_name: Experiment name
        **kwargs: Additional arguments for the logger
        
    Returns:
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    if log_type == 'csv':
        return CSVLogger(exp_name=exp_name, log_dir=log_dir, **kwargs)
    elif log_type == 'tensorboard':
        return TensorboardLogger(exp_name=exp_name, log_dir=log_dir, **kwargs)
    elif log_type == 'wandb':
        return WandbLogger(exp_name=exp_name, log_dir=log_dir, **kwargs)
    else:
        raise ValueError(f"Unknown logger type: {log_type}")


class GracefulShutdown:
    """Context manager for graceful shutdown on SIGINT."""
    
    def __init__(self, callback=None):
        self.callback = callback
        self._running = True
        self._original_handler = None
    
    def __enter__(self):
        self._original_handler = signal.signal(signal.SIGINT, self._handler)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal(signal.SIGINT, self._original_handler)
        return False
    
    def _handler(self, signum, frame):
        print("\nReceived interrupt signal. Shutting down gracefully...")
        self._running = False
        if self.callback:
            self.callback("Signal")
    
    @property
    def running(self):
        return self._running


def soft_update(target: nn.Module, source: nn.Module, tau: float):
    """
    Soft update of target network parameters.
    
    target = tau * source + (1 - tau) * target
    
    Args:
        target: Target network to update
        source: Source network to copy from
        tau: Soft update coefficient (typically small, e.g., 0.005)
    """
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(
            tau * source_param.data + (1.0 - tau) * target_param.data
        )


def hard_update(target: nn.Module, source: nn.Module):
    """
    Hard update of target network parameters.
    
    target = source
    
    Args:
        target: Target network to update
        source: Source network to copy from
    """
    target.load_state_dict(source.state_dict())


def check_tensor_validity(tensor: torch.Tensor, name: str) -> bool:
    """
    Check if a tensor contains NaN or Inf values.
    
    Args:
        tensor: Tensor to check
        name: Name for logging
        
    Returns:
        True if tensor is valid, False otherwise
    """
    has_nan = torch.isnan(tensor).any()
    has_inf = torch.isinf(tensor).any()
    
    if has_nan or has_inf:
        print(f"Warning: {name} has nan={has_nan}, inf={has_inf}")
        return False
    return True


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple:
    """
    Compute Generalized Advantage Estimation (GAE).
    
    Args:
        rewards: Tensor of rewards (batch_size, seq_len)
        values: Tensor of value estimates (batch_size, seq_len)
        dones: Tensor of done flags (batch_size, seq_len)
        next_value: Value estimate for the state after the last step
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        
    Returns:
        Tuple of (advantages, returns)
    """
    batch_size, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = 0
    
    for t in reversed(range(seq_len)):
        if t == seq_len - 1:
            next_val = next_value
        else:
            next_val = values[:, t + 1]
        
        delta = rewards[:, t] + gamma * next_val * (1 - dones[:, t]) - values[:, t]
        advantages[:, t] = last_gae = delta + gamma * gae_lambda * (1 - dones[:, t]) * last_gae
    
    returns = advantages + values
    return advantages, returns


class EpisodeTracker:
    """Track episode statistics during training."""
    
    def __init__(self):
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_count = 0
        self.current_reward = 0.0
        self.current_length = 0
    
    def step(self, reward: float, done: bool):
        """Update tracker with step result."""
        self.current_reward += reward
        self.current_length += 1
        
        if done:
            self.episode_rewards.append(self.current_reward)
            self.episode_lengths.append(self.current_length)
            self.episode_count += 1
            self.current_reward = 0.0
            self.current_length = 0
    
    def get_statistics(self) -> Dict[str, float]:
        """Get current statistics."""
        if len(self.episode_rewards) == 0:
            return {
                "mean_reward": 0.0,
                "mean_length": 0.0,
                "episode_count": self.episode_count,
            }
        
        return {
            "mean_reward": np.mean(self.episode_rewards[-100:]),
            "mean_length": np.mean(self.episode_lengths[-100:]),
            "episode_count": self.episode_count,
        }
