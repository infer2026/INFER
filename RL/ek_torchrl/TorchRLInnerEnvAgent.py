"""
TorchRL-based DRQN agent for the inner environment.

This module implements the inner environment agent using TorchRL's DQN with RNN approach,
following the tutorial at https://docs.pytorch.org/rl/0.6/tutorials/dqn_with_rnn.html

The agent uses an LSTM-based Q-network to handle the sequential nature of feature
generation within episodes.
"""

import os
import random
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensordict import TensorDict
from torchrl.record import TensorboardLogger, WandbLogger

from Data.Dataset import Dataset
from RL.Env.ExploreKitInnerEnv import ExploreKitInnerEnv, DatasetWithIndexAndSelectedCols
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Env.FeaturesCache.DatasetScoreCache import DatasetScoreCache, ScoreMetrics
from RL.AgentUtils import format_process_ram_status
from RL.Env.RewardShaping import RewardShapingConfig, TerminalRewardShaper
from RL.ek_torchrl.TorchRLEnvWrapper import ExploreKitInnerEnvWrapper
from RL.ek_torchrl.networks.RecurrentQNetworks import (
    RecurrentQNetwork,
    RecurrentQValueActor,
    EpisodeAwareReplayBuffer,
)
from RL.ek_torchrl.utils import (
    SimpleMovingAverage,
    seed_torch,
    save_checkpoint,
    load_checkpoint,
    save_training_weights,
    load_training_weights,
    get_guid_from_log_folder,
    GracefulShutdown,
    soft_update,
    check_tensor_validity,
    ModelCheckpoint,
    episode_list_to_tensor,
    save_obs_scaler,
)
from RL.logs.ExploreKitEnvLogger import BaseLogger
from RL.PlotUtils import plot


# Environment parameters
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_name = "DRQN_TorchRLInnerAgent"
seed = 1
model_name += '_' + ('cuda' if torch.cuda.is_available() else 'cpu')

# Cache paths
parentbase_features_path = "runs/FeaturesCache/parentbase_features.cache"
inbetween_features_path = "runs/FeaturesCache/inbetween_features.cache"
dataset_scores_cache_folder = "runs/FeaturesCache/"


def _random_valid_action(
    available_actions: np.ndarray,
    finish_action: Optional[int] = None,
) -> int:
    """Uniform sample over masked valid actions (or FINISH if the mask is empty)."""
    valid = np.where(available_actions == 1)[0]
    if len(valid) == 0:
        if finish_action is not None:
            print("Warning: inner inference action mask is empty; using FINISH action")
            return finish_action
        raise RuntimeError("inner inference action mask has no valid actions")
    return int(np.random.choice(valid))


def _sample_masked_inference_action(
    q_values: torch.Tensor,
    available_actions: np.ndarray,
    *,
    temperature: float = 0.3,
    finish_action: Optional[int] = None,
) -> int:
    """Temperature-softmax sample over valid actions; uniform fallback when probs are invalid."""
    valid = np.flatnonzero(available_actions == 1)
    if len(valid) == 0:
        return _random_valid_action(available_actions, finish_action)

    mask = torch.as_tensor(available_actions == 1, device=q_values.device)
    probs = torch.softmax(q_values.masked_fill(~mask, float("-inf")) / temperature, dim=-1)
    if not torch.isfinite(probs).all() or probs.sum() <= 0:
        print("Warning: invalid action probabilities; sampling uniformly over valid actions")
        return int(np.random.choice(valid))

    return int(torch.multinomial(probs, num_samples=1).item())


def _generated_feature_or_none(inner_env: ExploreKitInnerEnv) -> Optional[pd.Series]:
    """Return the engineered feature only when the episode produced exactly one new feature."""
    if len(inner_env.selected_features) != 1:
        return None
    feat = inner_env.selected_features[0]
    input_names = {f.name for f in inner_env.features}
    if feat.name in input_names:
        return None
    return feat


class TorchRLInnerEnvAgent:
    """
    DRQN (Deep Recurrent Q-Network) agent for the inner environment using TorchRL.
    
    This agent handles:
    - Feature generation through operator selection
    - LSTM-based Q-learning for sequential decision making
    - Episode-based replay buffer with prioritization
    - Action masking for valid operator selection
    """
    
    # Hyperparameters (matching InnerEnvWrapper)
    batch_size = 128
    learning_rate = 5e-4
    gamma = 0.99
    min_epi_num = 64  # Start training after this many episodes
    episodes = 100_000
    print_per_iter = 20
    checkpoint_per_iter = 1_000
    target_update_period = 8
    eps_start = 0.9
    eps_end = 0.005
    eps_reanneal_period = 25_000
    tau = 1e-2  # Soft update coefficient
    max_step = 10
    
    # DRQN specific parameters
    random_update = True  # Random sequence sampling vs sequential
    # Match episode length (max_step); values > max_step only add padding in replay sampling.
    lookup_step = max_step
    buffer_size = 10000
    max_epi_step = max_step
    hidden_size = 256
    
    def __init__(
        self,
        datasets: list[Dataset],
        dataset_based_feature_cache: DatasetBasedFeatureCache,
        logs_folder: str,
        env_logger: BaseLogger,
        optional_model_parameters_filepath: str = None,
        use_wandb: bool = False,
        reward_config: RewardShapingConfig = None,
    ):
        self.logs_folder = logs_folder
        self.reward_shaper = TerminalRewardShaper(reward_config)
        self.checkpoint_filepath = os.path.join(
            self.logs_folder,
            f"{model_name}_{get_guid_from_log_folder(self.logs_folder)}_checkpoint.pth"
        )
        
        if optional_model_parameters_filepath is None:
            self.model_weights_filepath = os.path.join(
                self.logs_folder,
                f"{model_name}_{get_guid_from_log_folder(self.logs_folder)}_weights.pth"
            )
        else:
            self.model_weights_filepath = optional_model_parameters_filepath
        
        # Create environment
        self._env = ExploreKitInnerEnv(
            datasets,
            env_logger,
            parentbase_features_path,
            inbetween_features_path,
            dataset_based_feature_cache,
            DatasetScoreCache(dataset_scores_cache_folder, datasets),
            reward_shaper=self.reward_shaper,
        )
        
        self.obs_scaler_filepath = os.path.join(self.logs_folder, "scaler_inner.pt")
        # Wrap environment for TorchRL
        self.env = ExploreKitInnerEnvWrapper(
            self._env, device=device, obs_scaler_path=self.obs_scaler_filepath
        )
        
        # Get dimensions
        observation_dim = self._env.get_observation_space()
        action_dim = self._env.get_action_space()
        
        # Create Q-networks (policy and target)
        self.Q = RecurrentQNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_size=self.hidden_size,
            num_lstm_layers=2,
            dropout=0.15,
        ).to(device)
        
        self.Q_target = RecurrentQNetwork(
            observation_dim=observation_dim,
            action_dim=action_dim,
            hidden_size=self.hidden_size,
            num_lstm_layers=2,
            dropout=0.15,
        ).to(device)
        
        # Copy weights to target network
        self.Q_target.load_state_dict(self.Q.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.Q.parameters(), lr=self.learning_rate)
        
        # Set random seeds
        np.random.seed(seed)
        random.seed(seed)
        seed_torch(seed)
        
        # Progress checkpoint and weights are separate files (see InnerEnvAgent).
        checkpoint = load_checkpoint(self.checkpoint_filepath, device)
        if checkpoint is not None:
            print(f'{model_name}: Using existing checkpoint')
            self.epsilon = checkpoint.epsilon
            self.epoch = checkpoint.epoch
            self.episode_number = checkpoint.episode_numbers
            self.episode_reward = checkpoint.episode_rewards
            self.episode_loss = checkpoint.episode_losses
            if not load_training_weights(self.Q, self.optimizer, self.model_weights_filepath, device):
                print(f'{model_name}: Warning: checkpoint loaded but weights file missing')
        else:
            if load_training_weights(self.Q, self.optimizer, self.model_weights_filepath, device):
                print(f'{model_name}: Using existing weights without existing checkpoint')
            else:
                print(f'{model_name}: Using new weights for network')

            self.epoch = 0
            self.epsilon = self.eps_start
            self.episode_number = []
            self.episode_reward = []
            self.episode_loss = [0.0]
        
        # Ensure target network is synced
        self.Q_target.load_state_dict(self.Q.state_dict())
        
        # Episode replay buffer
        self.episode_memory = EpisodeAwareReplayBuffer(
            buffer_size=self.buffer_size,
            max_episode_length=self.max_epi_step + 1,
            batch_size=self.batch_size,
            observation_dim=observation_dim,
            action_dim=action_dim,
            priority_ratio=0.2,
            device=device,
        )
        
        # Statistics tracking
        self.losses_sma = SimpleMovingAverage(window_size=50)
        self.reward_sma = SimpleMovingAverage(window_size=100)
        self.global_step = 0
        
        # Logger setup
        self.use_wandb = use_wandb
        if use_wandb:
            self.logger = WandbLogger(
                exp_name=model_name,
                log_dir=logs_folder,
            )
        else:
            self.logger = TensorboardLogger(
                exp_name=model_name,
                log_dir=logs_folder,
            )
        
        # Graceful shutdown
        self._running = True
        signal.signal(signal.SIGINT, lambda sig, frame: self.stop('Signal'))
        
        print(f'{model_name=},{self.batch_size=},{self.learning_rate=},{self.gamma=},'
              f'{self.min_epi_num=},{self.episodes=},{self.print_per_iter=},'
              f'{self.target_update_period=},{self.eps_start=},{self.eps_end=},'
              f'{self.eps_reanneal_period=},{self.tau=},{self.max_step=}')
    
    def _compute_epsilon(self, epoch: int) -> float:
        """Cosine epsilon schedule with optional re-anneal every eps_reanneal_period episodes."""
        local_epoch = epoch % self.eps_reanneal_period
        progress = local_epoch / self.eps_reanneal_period
        return self.eps_end + 0.5 * (self.eps_start - self.eps_end) * (1 + np.cos(np.pi * progress))
    
    def inference(
        self,
        selected_dataset_and_columns: DatasetWithIndexAndSelectedCols,
        use_random_walk: bool = False
    ) -> Tuple[float, pd.Series, float]:
        """
        Run inference to generate a new feature.
        
        Args:
            selected_dataset_and_columns: Dataset and selected columns for feature generation
            use_random_walk: If True, use random actions instead of policy
            
        Returns:
            Tuple of (relative_error_reduction, generated_feature, auc_score)
        """
        with self._env.logger.logger_eval_mode_context():
            self.env.set_obs_normalizer_training(False)
            was_training = self.Q.training
            self.Q.eval()
            try:
                return self._inference_episode(
                    selected_dataset_and_columns, use_random_walk
                )
            finally:
                if was_training:
                    self.Q.train()

    def _inference_episode(
        self,
        selected_dataset_and_columns: DatasetWithIndexAndSelectedCols,
        use_random_walk: bool,
    ) -> Tuple[float, pd.Series, float]:
        """Run one feature-generation episode (caller sets eval mode and scaler)."""
        obs = self._env.reset(selected_dataset_and_columns)
        obs = self.env._normalize_observation(obs)

        h, c = self.Q.init_hidden_state(batch_size=1, device=device)

        finish_action = self._env.actions_space - 1
        for t in range(self.max_step):
            available_actions = self._env.get_available_actions_vector()
            obs_tensor = torch.from_numpy(obs).float().to(device).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                if use_random_walk:
                    action = _random_valid_action(available_actions, finish_action)
                else:
                    q_values, h, c = self.Q(obs_tensor, (h, c))
                    action = _sample_masked_inference_action(
                        q_values.squeeze(0).squeeze(0),
                        available_actions,
                        temperature=0.3,
                        finish_action=finish_action,
                    )

            action_result = self._env.step(action)
            obs = self.env._normalize_observation(action_result.new_state)

            if action_result.done:
                score = self._env.dataset_score_cache.get_score(
                    self._env.current_dataset,
                    self._env.current_dataset.df,
                    selected_dataset_and_columns.extra_features,
                )

                shaper = self._env.reward_shaper
                generated = _generated_feature_or_none(self._env)
                if shaper.config.is_default():
                    # Exact legacy reward: 100*clip(RRE_AUC,0,100) + 5*sign(RRE_AUC).
                    baseline_error = 1 - score
                    new_error = 1 - (score + self._env.last_improve_delta)
                    if new_error < 1e-6:
                        relative_error_reduction = 1.0
                    elif baseline_error < 1e-6:
                        relative_error_reduction = 1.0
                    else:
                        relative_error_reduction = (baseline_error - new_error) / baseline_error
                    reward = (
                        100 * np.clip(relative_error_reduction, 0, 100)
                        + 5 * np.sign(relative_error_reduction)
                    )
                else:
                    baseline_metrics = self._env.last_baseline_metrics or ScoreMetrics(auc=score)
                    new_metrics = self._env.last_new_metrics or ScoreMetrics(
                        auc=score + self._env.last_improve_delta)
                    reward = shaper.terminal_reward(
                        baseline_metrics, new_metrics,
                        dataset_name=self._env.current_dataset.name,
                        fingerprint=generated.name if generated is not None else "",
                    )

                return (
                    reward,
                    generated,
                    score + self._env.last_improve_delta,
                )

        raise Exception("Code shouldn't reach here - max steps exceeded")

    def train(self, current_epochs_limit: int = None):
        """
        Train the agent using DRQN.
        
        Args:
            current_epochs_limit: Maximum number of epochs to train
        """
        if current_epochs_limit is None:
            current_epochs_limit = self.episodes
        
        self.Q.train()
        self.Q_target.train()
        self.env.set_obs_normalizer_training(True)
        
        epochs_trained = 0
        
        with GracefulShutdown(lambda reason: self.stop(reason)) as shutdown:
            while (self.epoch < self.episodes) and (epochs_trained < current_epochs_limit):
                if not self._running or not shutdown.running:
                    break
                
                # Reset via wrapper so observation normalization matches collector path
                reset_td = self.env.reset()
                obs = reset_td["observation"].detach().cpu().numpy().squeeze()
                
                # Initialize hidden state
                h, c = self.Q.init_hidden_state(batch_size=1, device=device)
                
                # Episode storage
                episode_observations = []
                episode_actions = []
                episode_rewards = []
                episode_next_observations = []
                episode_dones = []
                episode_action_masks = []
                
                score = 0
                score_sum = 0
                
                for t in range(self.max_step):
                    available_actions_vec = self._env.get_available_actions_vector()
                    
                    # Convert observation to tensor
                    obs_tensor = torch.from_numpy(obs).float().to(device).unsqueeze(0).unsqueeze(0)
                    action_mask = torch.as_tensor(available_actions_vec, dtype=torch.float32, device=device)
                    
                    # Sample action with epsilon-greedy
                    if random.random() < self.epsilon:
                        indices = np.where(available_actions_vec == 1)[0]
                        action = np.random.choice(indices)
                    else:
                        with torch.no_grad():
                            q_values, h, c = self.Q(obs_tensor, (h, c))
                            q_values = q_values.squeeze(0).squeeze(0)
                            q_values[available_actions_vec != 1] = float('-inf')
                            action = q_values.argmax().item()
                    
                    # Step environment
                    action_result = self._env.step(action)
                    obs_prime = self.env._normalize_observation(action_result.new_state)
                    
                    # Store transition
                    episode_observations.append(obs)
                    episode_actions.append(action)
                    episode_rewards.append(action_result.reward / 100.0)
                    episode_next_observations.append(obs_prime)
                    episode_dones.append(action_result.done)
                    episode_action_masks.append(available_actions_vec)
                    
                    obs = obs_prime
                    score += action_result.reward
                    score_sum += action_result.reward
                    
                    # Train if enough episodes in buffer
                    if len(self.episode_memory) >= self.min_epi_num:
                        loss = self._train_step()
                        mean_loss = self.losses_sma.add_and_get_moving_average(loss.item())
                        self.episode_loss.append(mean_loss)
                        
                        # Soft update target network
                        if (self.global_step + 1) % self.target_update_period == 0:
                            soft_update(self.Q_target, self.Q, self.tau)
                    
                    self.global_step += 1
                    
                    if action_result.done:
                        break
                
                # Add episode to replay buffer
                if len(episode_observations) > 0:
                    self.episode_memory.add_episode(
                        observations=episode_list_to_tensor(
                            episode_observations, dtype=torch.float32, device=device
                        ),
                        actions=episode_list_to_tensor(
                            episode_actions, dtype=torch.long, device=device
                        ),
                        rewards=episode_list_to_tensor(
                            episode_rewards, dtype=torch.float32, device=device
                        ),
                        next_observations=episode_list_to_tensor(
                            episode_next_observations, dtype=torch.float32, device=device
                        ),
                        dones=episode_list_to_tensor(
                            episode_dones, dtype=torch.bool, device=device
                        ),
                        action_masks=episode_list_to_tensor(
                            episode_action_masks, dtype=torch.float32, device=device
                        ),
                        episode_length=len(episode_observations),
                    )
                
                self.epsilon = self._compute_epsilon(self.epoch)
                self.reward_sma.add_value(score)
                
                # Logging
                if self.epoch % self.print_per_iter == 0 and self.epoch != 0:
                    mean_reward = score_sum / self.print_per_iter
                    self.episode_number.append(self.epoch)
                    self.episode_reward.append(mean_reward)
                    
                    print(f"Agent:{model_name}, n_episode: {self.epoch}, "
                          f"score: {mean_reward:.1f}, "
                          f"n_buffer: {len(self.episode_memory)}, "
                          f"eps: {self.epsilon * 100:.1f}%, "
                          f"loss: {self.episode_loss[-1]} | {format_process_ram_status()}")
                    
                    # Log to wandb/tensorboard
                    self.logger.log_scalar("train/loss", self.episode_loss[-1], self.epoch)
                    self.logger.log_scalar("train/reward", mean_reward, self.epoch)
                    self.logger.log_scalar("train/epsilon", self.epsilon, self.epoch)
                    
                    score_sum = 0.0
                
                # Checkpoint
                if self.epoch % self.checkpoint_per_iter == 0 and self.epoch != 0:
                    self._save_checkpoint()
                
                self.epoch += 1
                epochs_trained += 1
    
    def _train_step(self) -> torch.Tensor:
        """Perform one training step."""
        # Sample from replay buffer
        batch = self.episode_memory.sample(lookup_step=self.lookup_step)
        
        observations = batch["observation"]
        actions = batch["action"]
        rewards = batch["reward"]
        next_observations = batch["next_observation"]
        dones = batch["done"]
        episode_lengths = batch["episode_length"]
        
        # Initialize hidden states for batch
        batch_size = observations.shape[0]
        h_target, c_target = self.Q_target.init_hidden_state(batch_size, device=device)
        h, c = self.Q.init_hidden_state(batch_size, device=device)
        
        # Target network forward pass
        with torch.no_grad():
            q_target, _, _ = self.Q_target(next_observations, (h_target, c_target), episode_lengths)
            q_target_max = q_target.max(dim=-1)[0]
            targets = rewards + self.gamma * q_target_max * (1 - dones.float())
        
        # Policy network forward pass
        q_out, _, _ = self.Q(observations, (h, c), episode_lengths)
        
        # Gather Q-values for taken actions
        q_a = q_out.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Compute loss
        loss = F.smooth_l1_loss(q_a, targets)
        
        # Check for NaN
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN or Inf in loss, returning zero loss")
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss
    
    def stop(self, reason: str):
        """Stop training gracefully."""
        if self._running:
            self._running = False
        print('Stopping. reason: ' + reason)
    
    def close(self):
        """Clean up resources and save final state."""
        # Plot training curves
        losses = self.episode_loss[10:]
        title = f'{model_name=}'
        params = (f'gamma={self.gamma}, batchSize={self.batch_size}, '
                  f'epsReanneal={self.eps_reanneal_period}, targetUpdatePeriod={self.target_update_period}, '
                  f'bufferSize={self.buffer_size}')
        
        plot(self.episode_number, self.episode_reward, 'Episode', 'Reward',
             file_prefix=title, title=params, folder_to_save=self.logs_folder)
        
        plot(list(range(len(losses))), losses, 'Step', 'Loss',
             file_prefix='loss_' + model_name, title='loss',
             folder_to_save=self.logs_folder, legends=None,
             xlim=None, ylim=(0, 3 * np.mean(losses)) if len(losses) > 0 else None)
        
        # Close environment
        self._env.close()
        
        # Save final progress checkpoint and target-network weights
        finished_gracefully = self._running
        self._save_checkpoint(finished=finished_gracefully)
        save_training_weights(self.Q_target, self.optimizer, self.model_weights_filepath)
        
        # Close logger
        if hasattr(self.logger, 'close'):
            self.logger.close()
    
    def _save_checkpoint(self, finished: bool = False):
        """Save training progress and current network weights to separate files."""
        save_checkpoint(
            ModelCheckpoint(
                epoch=self.epoch,
                epsilon=self.epsilon,
                finished=finished,
                episode_numbers=self.episode_number,
                episode_rewards=self.episode_reward,
                episode_losses=self.episode_loss,
            ),
            self.checkpoint_filepath,
        )
        save_training_weights(self.Q, self.optimizer, self.model_weights_filepath)
        self.env.save_obs_scaler()


# Wrapper class for compatibility with existing code
class InnerEnvWrapper:
    """
    Wrapper class that provides the same interface as the original InnerEnvWrapper.
    
    This allows the TorchRL implementation to be used as a drop-in replacement
    in the outer environment agent.
    """
    
    def __init__(
        self,
        datasets: list[Dataset],
        dataset_based_feature_cache: DatasetBasedFeatureCache,
        logs_folder: str,
        env_logger: BaseLogger,
        optional_model_parameters_filepath: str = None,
        use_wandb: bool = False,
        reward_config: RewardShapingConfig = None,
    ):
        self.agent = TorchRLInnerEnvAgent(
            datasets=datasets,
            dataset_based_feature_cache=dataset_based_feature_cache,
            logs_folder=logs_folder,
            env_logger=env_logger,
            optional_model_parameters_filepath=optional_model_parameters_filepath,
            use_wandb=use_wandb,
            reward_config=reward_config,
        )
    
    def inference(
        self,
        selected_dataset_and_columns: DatasetWithIndexAndSelectedCols,
        use_random_walk: bool = False
    ) -> Tuple[float, pd.Series, float]:
        """Run inference to generate a new feature."""
        return self.agent.inference(selected_dataset_and_columns, use_random_walk)
    
    def train(self, current_epochs_limit: int = None):
        """Train the agent."""
        return self.agent.train(current_epochs_limit)
    
    def stop(self, reason: str):
        """Stop training."""
        return self.agent.stop(reason)
    
    def close(self):
        """Clean up resources."""
        return self.agent.close()
    
    @property
    def env(self):
        """Access to the underlying environment."""
        return self.agent._env