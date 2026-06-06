"""
TorchRL-based PPO agent for the outer environment.

This module implements the outer environment agent using TorchRL's PPO implementation,
matching the functionality of StableOuterEnvAgent but with TorchRL components.
"""

import os
import random
import signal
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tensordict import TensorDict
from torchrl.collectors import Collector
from torchrl.data import ReplayBuffer, LazyTensorStorage, TensorDictReplayBuffer
from torchrl.envs import EnvBase
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from torchrl.record import TensorboardLogger, WandbLogger

from Data.Dataset import Dataset
from RL.Env.ExploreKitOuterEnv import ExploreKitOuterEnv
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.ek_torchrl.TorchRLEnvWrapper import ExploreKitOuterEnvWrapper
from RL.ek_torchrl.networks.ActorCriticNetworks import create_actor_critic_operator
from RL.ek_torchrl.utils import (
    SimpleMovingAverage,
    seed_torch,
    save_checkpoint,
    load_checkpoint,
    save_training_weights,
    load_training_weights,
    get_guid_from_log_folder,
    GracefulShutdown,
    EpisodeTracker,
    ModelCheckpoint,
    save_obs_scaler,
)
from RL.AgentUtils import format_process_ram_status
from RL.logs.ExploreKitEnvLogger import BaseLogger
from RL.PlotUtils import plot


# Environment parameters
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_name = f"PPO_TorchRLOuterAgent_{device}"
seed = 1


class TorchRLOuterEnvAgent:
    """
    PPO agent for the outer environment using TorchRL.
    
    This agent handles:
    - Feature selection from datasets
    - Interaction with the inner environment agent
    - PPO training with action masking
    - Checkpoint management
    - Logging via wandb/TensorBoard
    """
    
    # Hyperparameters (matching StableOuterEnvAgent)
    batch_size = 128
    learning_rate = 3e-4  # cosine-annealed to learning_rate_end over training
    learning_rate_end = 3e-5
    gamma = 0.99
    episodes = 10_000
    print_per_iter = 5
    checkpoint_per_iter = 1_000
    max_step = 4 * 5  # 20 steps
    
    # PPO specific parameters
    n_steps = 256
    n_epochs = 4  # PPO epochs per update
    clip_epsilon = 0.2
    gae_lambda = 0.9
    entropy_coef_start = 0.05
    entropy_coef_end = 0.005
    value_coef = 0.5
    max_grad_norm = 0.5
    
    def __init__(
        self,
        innerEnvAgent: InnerEnvWrapper,
        datasets: list[Dataset],
        dataset_based_cache: DatasetBasedFeatureCache,
        logs_folder: str,
        env_logger: BaseLogger,
        auc_logger: BaseLogger,
        optional_model_parameters_filepath: str = None,
        use_wandb: bool = False,
    ):
        self.logs_folder = logs_folder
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
        
        # Set up datasets
        datasets = {dataset.name: dataset for dataset in datasets}
        self.dataset_names = list(datasets.keys())
        
        # Create environment
        self._inner_env_agent = innerEnvAgent
        self._env = ExploreKitOuterEnv(
            innerEnvAgent, datasets, 4, env_logger, auc_logger, dataset_based_cache
        )
        
        self.obs_scaler_filepath = os.path.join(self.logs_folder, "scaler_outer.pt")
        # Wrap environment for TorchRL
        self.env = ExploreKitOuterEnvWrapper(
            self._env, device=device, obs_scaler_path=self.obs_scaler_filepath
        )
        
        # Create actor-critic network and TorchRL operators (single shared module)
        self.actor, self.critic, self.actor_critic = create_actor_critic_operator(
            observation_spec=self.env.observation_spec,
            action_spec=self.env.action_spec,
            net_arch={"pi": [256, 256], "vf": [256, 256]},
            device=device,
        )
        
        # Optimizer
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=self.learning_rate)
        
        # PPO Loss
        self.ppo_loss = ClipPPOLoss(
            actor_network=self.actor,
            critic_network=self.critic,
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coef_start,
            critic_coeff=self.value_coef,
        )
        self.ppo_loss.make_value_estimator(
            ValueEstimators.GAE,
            gamma=self.gamma,
            lmbda=self.gae_lambda,
        )
        
        # Set random seeds
        np.random.seed(seed)
        random.seed(seed)
        seed_torch(seed)
        
        # Load checkpoint if exists
        checkpoint = load_checkpoint(self.checkpoint_filepath, device)
        if checkpoint is not None and not checkpoint.finished:
            print(f'{model_name}: Using existing checkpoint')
            self.current_epoch = checkpoint.epoch + 1
            self.episode_number = checkpoint.episode_numbers
            self.episode_reward = checkpoint.episode_rewards
            self.episode_loss = checkpoint.episode_losses
            if not load_training_weights(
                self.actor_critic, self.optimizer, self.model_weights_filepath, device
            ):
                print(f'{model_name}: Warning: checkpoint loaded but weights file missing')
        else:
            if load_training_weights(
                self.actor_critic, self.optimizer, self.model_weights_filepath, device
            ):
                print(f'{model_name}: Using existing weights without existing checkpoint')
            self.current_epoch = 0
            self.episode_number = []
            self.episode_reward = []
            self.episode_loss = [0.0]
        
        # Statistics tracking
        self.epoch_reward = 0
        self.accumulated_rewards = 0
        self.loss_sma = SimpleMovingAverage(window_size=30)
        self.reward_sma = SimpleMovingAverage(window_size=30)
        
        # Episode tracker
        self.episode_tracker = EpisodeTracker()
        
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
        
        print(f'{model_name=},{self.batch_size=},{self.learning_rate=},{self.learning_rate_end=},'
              f'{self.gamma=},{self.episodes=},{self.print_per_iter=},{self.n_steps=},'
              f'{self.n_epochs=},{self.clip_epsilon=},{self.gae_lambda=}')
    
    def train(self, current_epochs_limit: int = None):
        """
        Train the agent using PPO.
        
        Args:
            current_epochs_limit: Maximum number of epochs to train
        """
        if current_epochs_limit is None:
            if self.current_epoch >= self.episodes:
                return
            current_epochs_limit = self.episodes - self.current_epoch
        
        self.env.set_obs_normalizer_training(True)
        collector = Collector(
            self.env,
            self.actor,
            frames_per_batch=self.n_steps,
            total_frames=current_epochs_limit * self.n_steps,
            device=device,
        )
        
        epochs_trained = 0
        
        with GracefulShutdown(lambda reason: self.stop(reason)) as shutdown:
            for batch in collector:
                if not self._running or not shutdown.running:
                    break
                
                if epochs_trained >= current_epochs_limit:
                    break
                
                batch = batch.to(device)

                progress = min(self.current_epoch / max(self.episodes, 1), 1.0)
                self.ppo_loss.entropy_coeff = (
                    self.entropy_coef_end
                    + (self.entropy_coef_start - self.entropy_coef_end) * (1.0 - progress)
                )

                # Cosine learning-rate decay (resume-safe: derived from current_epoch).
                current_lr = (
                    self.learning_rate_end
                    + 0.5 * (self.learning_rate - self.learning_rate_end)
                    * (1.0 + np.cos(np.pi * progress))
                )
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = current_lr

                for _ in range(self.n_epochs):
                    loss_td = self.ppo_loss(batch)

                    policy_loss = loss_td["loss_objective"]
                    value_loss = loss_td.get("loss_critic", torch.tensor(0.0, device=device))
                    entropy_loss = loss_td.get("loss_entropy", torch.tensor(0.0, device=device))
                    
                    total_loss = policy_loss + value_loss + entropy_loss
                    
                    # Check for NaN
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        print(f"Warning: NaN or Inf in loss, skipping update")
                        continue
                    
                    # Backward pass
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                
                # Track metrics
                mean_loss = self.loss_sma.add_and_get_moving_average(total_loss.item())
                self.episode_loss.append(mean_loss)
                
                rewards = batch.get(("next", "reward"), batch.get("reward")).cpu().numpy()
                dones = batch.get(("next", "done"), batch.get("done")).cpu().numpy()
                
                for r, d in zip(rewards.flatten(), dones.flatten()):
                    self.epoch_reward += r
                    self.episode_tracker.step(r, d)
                    
                    if d:
                        self.reward_sma.add_value(self.epoch_reward)
                        self.accumulated_rewards += self.epoch_reward
                        self.epoch_reward = 0
                
                # Logging
                if self.current_epoch % self.print_per_iter == 0 and self.current_epoch != 0:
                    self.episode_number.append(self.current_epoch)
                    self.episode_reward.append(self.accumulated_rewards / self.print_per_iter)
                    
                    stats = self.episode_tracker.get_statistics()
                    print(f"Agent:{model_name}, n_episode: {self.current_epoch}, "
                          f"score: {self.accumulated_rewards / self.print_per_iter:.1f}, "
                          f"loss: {self.episode_loss[-1]:.4f} | {format_process_ram_status()}")
                    
                    # Log to wandb/tensorboard
                    self.logger.log_scalar("train/loss", mean_loss, self.current_epoch)
                    self.logger.log_scalar("train/reward", stats["mean_reward"], self.current_epoch)
                    
                    self.accumulated_rewards = 0
                
                # Checkpoint
                if self.current_epoch % self.checkpoint_per_iter == 0 and self.current_epoch != 0:
                    self._save_checkpoint()
                
                self.current_epoch += 1
                epochs_trained += 1
        
        collector.shutdown()
    
    def inference(self, number_of_experiments: int, use_full_random: bool = False):
        """
        Run inference on the trained agent.
        
        Args:
            number_of_experiments: Number of successful experiments per dataset
            use_full_random: If True, use random actions instead of policy
        """
        self._env.use_inner_env_random_walk = use_full_random
        self.env.set_obs_normalizer_training(False)
        self.actor_critic.eval()
        
        max_num_of_tries = int(number_of_experiments * 1.5)
        
        for dataset_name in self._env.datasets.keys():
            print(f'{"-" * 30}')
            successful_experiments = 0
            
            for i in range(max_num_of_tries):
                # Reset environment with selected dataset
                tensordict = self.env.reset(options={'selected_dataset_name': dataset_name})
                
                done = False
                step_count = 0
                
                while not done and step_count < self.max_step:
                    with torch.no_grad():
                        if use_full_random:
                            # Random action
                            action_mask = tensordict["action_mask"]
                            valid_actions = (action_mask == 1).nonzero(as_tuple=True)[0]
                            if len(valid_actions) > 0:
                                action = valid_actions[torch.randint(len(valid_actions), (1,))].item()
                            else:
                                action = 0
                            action = torch.tensor(action, device=device)
                        else:
                            # Policy action
                            action = self.actor(tensordict)["action"]
                    
                    # Step environment
                    tensordict = self.env.step(tensordict.set("action", action))
                    done = tensordict["done"].item()
                    step_count += 1
                
                # Check if experiment was successful
                if len(self._env.generated_features_names) == self._env.NUM_OF_NEW_FEATURES:
                    os.makedirs(self.logs_folder, exist_ok=True)
                    self._env.temp_previous_dataset.df.to_pickle(
                        f'{self.logs_folder}/gen_{dataset_name}_{successful_experiments}.pkl'
                    )
                    successful_experiments += 1
                
                if successful_experiments == number_of_experiments:
                    break
            
            if successful_experiments != number_of_experiments:
                print(f"Warning: failed to get {number_of_experiments} successful results for {dataset_name}")
        
        self.actor_critic.train()
    
    def stop(self, reason: str):
        """Stop training gracefully."""
        if self._running:
            self._running = False
        print('Stopping. reason: ' + reason)
    
    def close(self):
        """Clean up resources and save final state."""
        # Plot training curves
        losses = self.episode_loss[10:]  # Skip first losses
        title = f'{model_name=}'
        params = (f'gamma={self.gamma}, batchSize={self.batch_size}, '
                  f'n_steps={self.n_steps}, clip_epsilon={self.clip_epsilon}')
        
        plot(self.episode_number, self.episode_reward, 'Episode', 'Reward',
             file_prefix=title, title=params, folder_to_save=self.logs_folder)
        
        plot(list(range(len(losses))), losses, 'Step', 'Loss',
             file_prefix='loss_' + model_name, title='loss',
             folder_to_save=self.logs_folder, legends=None,
             xlim=None, ylim=(0, 3 * np.mean(losses)) if len(losses) > 0 else None)
        
        # Close environment
        self._env.close()
        
        # Save final checkpoint
        finished_gracefully = self._running
        self._save_checkpoint(finished=finished_gracefully)
        save_training_weights(self.actor_critic, self.optimizer, self.model_weights_filepath)
        
        # Close logger
        if hasattr(self.logger, 'close'):
            self.logger.close()
    
    def _save_checkpoint(self, finished: bool = False):
        """Save training progress and network weights to separate files."""
        save_checkpoint(
            ModelCheckpoint(
                epoch=self.current_epoch,
                epsilon=0.0,
                finished=finished,
                episode_numbers=self.episode_number,
                episode_rewards=self.episode_reward,
                episode_losses=self.episode_loss,
            ),
            self.checkpoint_filepath,
        )
        save_training_weights(self.actor_critic, self.optimizer, self.model_weights_filepath)
        self.env.save_obs_scaler()
        self._env.checkpoint()