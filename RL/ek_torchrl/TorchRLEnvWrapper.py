"""
TorchRL environment wrappers for ExploreKit environments.

This module provides wrappers to make ExploreKitOuterEnv and ExploreKitInnerEnv
compatible with TorchRL's EnvBase interface.
"""

from typing import Optional, Dict, Any
import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs import EnvBase, GymWrapper
from torchrl.envs.utils import check_env_specs

from RL.Env.ExploreKitOuterEnv import ExploreKitOuterEnv
from RL.Env.ExploreKitInnerEnv import ExploreKitInnerEnv
from RL.ek_torchrl.utils import RunningMeanStd, load_obs_scaler, save_obs_scaler


class _ObservationNormalizerMixin:
    """Z-score normalize meta-feature slice of flat observations; skip action-mask tails."""

    def _init_obs_normalizer(self, obs_tail_size: int, scaler_path: Optional[str] = None):
        self._obs_tail_size = obs_tail_size
        obs_dim = self._env.get_observation_space()
        self._obs_meta_size = obs_dim - obs_tail_size
        if self._obs_meta_size <= 0:
            raise ValueError(
                f"obs_meta_size must be positive (obs_dim={obs_dim}, tail={obs_tail_size})"
            )
        self._obs_scaler_path = scaler_path
        self._obs_scaler: Optional[RunningMeanStd] = None
        if scaler_path:
            self._obs_scaler = load_obs_scaler(scaler_path, shape=(self._obs_meta_size,))
        if self._obs_scaler is None:
            self._obs_scaler = RunningMeanStd(shape=(self._obs_meta_size,))
        self._normalize_training = False

    def set_obs_normalizer_training(self, training: bool) -> None:
        self._normalize_training = training

    def save_obs_scaler(self) -> None:
        if self._obs_scaler_path:
            save_obs_scaler(self._obs_scaler, self._obs_scaler_path)

    def _normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        meta = obs[: self._obs_meta_size]
        tail = obs[self._obs_meta_size :]
        if self._normalize_training:
            self._obs_scaler.update(meta)
        meta_norm = self._obs_scaler.normalize(meta)
        return np.concatenate([meta_norm, tail]).astype(np.float32)


class ExploreKitOuterEnvWrapper(_ObservationNormalizerMixin, EnvBase):
    """
    TorchRL-compatible wrapper for ExploreKitOuterEnv.
    
    This wrapper handles:
    - Converting observations to TensorDict format
    - Managing action masks for valid action selection
    - Proper spec definitions for TorchRL
    """
    
    def __init__(
        self,
        env: ExploreKitOuterEnv,
        device=None,
        obs_scaler_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(device=device, **kwargs)
        self._env = env
        obs_tail_size = ExploreKitOuterEnv.MAX_NUM_OF_FEATURES + ExploreKitOuterEnv.NUM_OF_NEW_FEATURES
        self._init_obs_normalizer(obs_tail_size, obs_scaler_path)
        
        # Define observation and action specs based on the wrapped environment
        observation_size = env.get_observation_space()
        action_size = env.get_action_space()
        
        # Observation spec - continuous observation space
        self.observation_spec = self._make_observation_spec(observation_size)
        
        # Action spec - discrete action space
        self.action_spec = self._make_action_spec(action_size)

        from torchrl.data.tensor_specs import UnboundedContinuous
        self.reward_spec = UnboundedContinuous(
            shape=(1,), dtype=torch.float32, device=self.device
        )

        # Store the available actions mask
        self._action_mask = None
    
    def _make_observation_spec(self, observation_size: int):
        """Create observation spec for TorchRL."""
        from torchrl.data.tensor_specs import UnboundedContinuous, Composite
        
        return Composite(
            observation=UnboundedContinuous(shape=(observation_size,), device=self.device),
            action_mask=UnboundedContinuous(shape=(self._env.get_action_space(),), device=self.device),
        )
    
    def _make_action_spec(self, action_size: int):
        """Create action spec for TorchRL (discrete)."""
        from torchrl.data.tensor_specs import Categorical
        return Categorical(n=action_size, shape=(), device=self.device)
    
    def _reset(self, tensordict: Optional[TensorDict] = None, **kwargs) -> TensorDict:
        """Reset the environment and return initial observation."""
        if 'selected_dataset_name' in kwargs:
            obs, _ = self._env.reset(selected_dataset_name=kwargs['selected_dataset_name'])
        elif 'options' in kwargs:
            obs, _ = self._env.reset(options=kwargs['options'])
        else:
            obs, _ = self._env.reset()
        
        # Get action mask
        action_mask = self._env.get_available_actions_vector().astype(np.float32)
        
        obs = self._normalize_observation(obs)
        return TensorDict({
            "observation": torch.as_tensor(obs, dtype=torch.float32, device=self.device),
            "action_mask": torch.as_tensor(action_mask, dtype=torch.bool, device=self.device),
        }, batch_size=torch.Size([]))
    
    def _step(self, tensordict: TensorDict) -> TensorDict:
        """Execute one step in the environment."""
        action = tensordict["action"].item()
        obs, reward, done, truncated, info = self._env.step(action)
        
        # Get action mask for next observation
        action_mask = self._env.get_available_actions_vector().astype(np.float32)
        obs = self._normalize_observation(obs)
        
        done_tensor = torch.as_tensor([done], dtype=torch.bool, device=self.device)
        return TensorDict(
            {
                "observation": torch.as_tensor(obs, dtype=torch.float32, device=self.device),
                "action_mask": torch.as_tensor(action_mask, dtype=torch.bool, device=self.device),
                "reward": torch.as_tensor([reward], dtype=torch.float32, device=self.device),
                "done": done_tensor,
                "terminated": done_tensor.clone(),
            },
            batch_size=torch.Size([]),
        )

    def _set_seed(self, seed: Optional[int] = None):
        """Set random seed for the environment."""
        if seed is not None:
            np.random.seed(seed)

    def get_available_actions_vector(self) -> np.ndarray:
        """Get the current action mask."""
        return self._env.get_available_actions_vector()

    def set_options(self, options: Dict[str, Any]):
        """Set options for the next reset."""
        self._env.set_options(options)
    
    @property
    def datasets(self):
        """Access to the underlying datasets."""
        return self._env.datasets
    
    @property
    def generated_features_names(self):
        """Access to generated features names."""
        return self._env.generated_features_names
    
    @property
    def global_epoch(self):
        """Access to global epoch counter."""
        return self._env.global_epoch
    
    def checkpoint(self):
        """Save environment state."""
        return self._env.checkpoint()
    
    def close(self):
        """Clean up environment resources."""
        return self._env.close()


class ExploreKitInnerEnvWrapper(_ObservationNormalizerMixin, EnvBase):
    """
    TorchRL-compatible wrapper for ExploreKitInnerEnv.
    
    This wrapper handles:
    - Converting observations to TensorDict format
    - Managing action masks for valid action selection
    - Proper spec definitions for TorchRL
    """
    
    def __init__(
        self,
        env: ExploreKitInnerEnv,
        device=None,
        obs_scaler_path: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(device=device, **kwargs)
        self._env = env
        self._init_obs_normalizer(2 * env.get_action_space(), obs_scaler_path)
        
        # Define observation and action specs based on the wrapped environment
        observation_size = env.get_observation_space()
        action_size = env.get_action_space()
        
        # Observation spec - continuous observation space
        self.observation_spec = self._make_observation_spec(observation_size, action_size)
        
        # Action spec - discrete action space
        self.action_spec = self._make_action_spec(action_size)

        from torchrl.data.tensor_specs import UnboundedContinuous
        self.reward_spec = UnboundedContinuous(
            shape=(1,), dtype=torch.float32, device=self.device
        )

    def _make_observation_spec(self, observation_size: int, action_size: int):
        """Create observation spec for TorchRL."""
        from torchrl.data.tensor_specs import UnboundedContinuous, Composite
        
        return Composite(
            observation=UnboundedContinuous(shape=(observation_size,), device=self.device),
            action_mask=UnboundedContinuous(shape=(action_size,), device=self.device),
        )
    
    def _make_action_spec(self, action_size: int):
        """Create action spec for TorchRL (discrete)."""
        from torchrl.data.tensor_specs import Categorical
        return Categorical(n=action_size, shape=(), device=self.device)
    
    def _reset(self, tensordict: Optional[TensorDict] = None, **kwargs) -> TensorDict:
        """Reset the environment and return initial observation."""
        if 'selected_dataset_and_columns' in kwargs:
            obs = self._env.reset(selected_dataset_and_columns=kwargs['selected_dataset_and_columns'])
        else:
            obs = self._env.reset()
        
        # Get action mask
        action_mask = self._env.get_available_actions_vector().astype(np.float32)
        
        obs = self._normalize_observation(obs)
        return TensorDict({
            "observation": torch.as_tensor(obs, dtype=torch.float32, device=self.device),
            "action_mask": torch.as_tensor(action_mask, dtype=torch.bool, device=self.device),
        }, batch_size=torch.Size([]))
    
    def _step(self, tensordict: TensorDict) -> TensorDict:
        """Execute one step in the environment."""
        action = tensordict["action"].item()
        action_result = self._env.step(action)
        
        obs = action_result.new_state
        reward = action_result.reward
        done = action_result.done
        
        # Get action mask for next observation
        action_mask = self._env.get_available_actions_vector().astype(np.float32)
        obs = self._normalize_observation(obs)
        
        done_tensor = torch.as_tensor([done], dtype=torch.bool, device=self.device)
        return TensorDict(
            {
                "observation": torch.as_tensor(obs, dtype=torch.float32, device=self.device),
                "action_mask": torch.as_tensor(action_mask, dtype=torch.bool, device=self.device),
                "reward": torch.as_tensor([reward], dtype=torch.float32, device=self.device),
                "done": done_tensor,
                "terminated": done_tensor.clone(),
            },
            batch_size=torch.Size([]),
        )

    def _set_seed(self, seed: Optional[int] = None):
        """Set random seed for the environment."""
        if seed is not None:
            np.random.seed(seed)

    def get_available_actions_vector(self) -> np.ndarray:
        """Get the current action mask."""
        return self._env.get_available_actions_vector()

    @property
    def current_dataset(self):
        """Access to current dataset."""
        return self._env.current_dataset
    
    @property
    def selected_features(self):
        """Access to selected features."""
        return self._env.selected_features
    
    @property
    def last_improve_delta(self):
        """Access to last improvement delta."""
        return self._env.last_improve_delta
    
    @property
    def dataset_score_cache(self):
        """Access to dataset score cache."""
        return self._env.dataset_score_cache
    
    def checkpoint(self):
        """Save environment state."""
        return self._env.checkpoint()
    
    def close(self):
        """Clean up environment resources."""
        return self._env.close()


def wrap_outer_env(
    env: ExploreKitOuterEnv,
    device=None,
    obs_scaler_path: Optional[str] = None,
) -> ExploreKitOuterEnvWrapper:
    """
    Convenience function to wrap an ExploreKitOuterEnv.
    
    Args:
        env: The ExploreKitOuterEnv to wrap
        device: Torch device to use
        
    Returns:
        ExploreKitOuterEnvWrapper instance
    """
    wrapped = ExploreKitOuterEnvWrapper(env, device=device, obs_scaler_path=obs_scaler_path)
    # Verify the wrapper is correctly configured
    check_env_specs(wrapped)
    return wrapped


def wrap_inner_env(
    env: ExploreKitInnerEnv,
    device=None,
    obs_scaler_path: Optional[str] = None,
) -> ExploreKitInnerEnvWrapper:
    """
    Convenience function to wrap an ExploreKitInnerEnv.
    
    Args:
        env: The ExploreKitInnerEnv to wrap
        device: Torch device to use
        
    Returns:
        ExploreKitInnerEnvWrapper instance
    """
    wrapped = ExploreKitInnerEnvWrapper(env, device=device, obs_scaler_path=obs_scaler_path)
    # Verify the wrapper is correctly configured
    check_env_specs(wrapped)
    return wrapped
