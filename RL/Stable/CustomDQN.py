from typing import Union, Optional, Any

import torch as th
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import should_collect_more_steps
from stable_baselines3.common.vec_env import VecEnv
from torch.nn import functional as F
import numpy as np

from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import GymEnv, Schedule, TrainFreq, MaybeCallback, RolloutReturn, \
    TrainFrequencyUnit
from stable_baselines3.dqn.policies import DQNPolicy

from Utils.Logger import Logger


class CustomDQN(DQN):

    def __init__(self,
        policy: Union[str, type[DQNPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 1e-4,
        buffer_size: int = 1_000_000,  # 1e6
        learning_starts: int = 100,
        batch_size: int = 32,
        tau: float = 1.0,
        gamma: float = 0.99,
        train_freq: Union[int, tuple[int, str]] = 4,
        gradient_steps: int = 1,
        replay_buffer_class: Optional[type[ReplayBuffer]] = None,
        replay_buffer_kwargs: Optional[dict[str, Any]] = None,
        optimize_memory_usage: bool = False,
        target_update_interval: int = 10000,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        max_grad_norm: float = 10,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[th.device, str] = "auto",
        _init_setup_model: bool = True,
    ):
        super().__init__(policy, env, learning_rate, buffer_size, learning_starts, batch_size, tau, gamma, train_freq,
                         gradient_steps, replay_buffer_class, replay_buffer_kwargs, optimize_memory_usage,
                         target_update_interval, exploration_fraction, exploration_initial_eps, exploration_final_eps,
                         max_grad_norm, stats_window_size, tensorboard_log, policy_kwargs, verbose, seed, device,
                         _init_setup_model)

    @staticmethod
    def log_if_tensor_is_not_finite(tensor: th.Tensor, name: str) -> bool:
        if th.isnan(tensor).any() or th.isinf(tensor).any():
            Logger.Warn('Tensor {} has nan={} or inf={}'.format(name, th.isnan(tensor).any(), th.isinf(tensor).any()))
            return True
        return False

    @staticmethod
    def check_batchnorm_nans(model, step_desc="") -> bool:
        nan_exists = False
        for name, module in model.named_modules():
            if isinstance(module, (th.nn.BatchNorm1d, th.nn.BatchNorm2d, th.nn.BatchNorm3d)):
                rm = module.running_mean
                rv = module.running_var
                if not th.isfinite(rm).all():
                    nan_exists = True
                    print(f"[{step_desc}] NaNs detected in BatchNorm layer '{name}':")
                    print(f"  running_mean: {rm}")
                if not th.isfinite(rv).all():
                    nan_exists = True
                    print(f"[{step_desc}] NaNs detected in BatchNorm layer '{name}':")
                    print(f"  running_var:  {rv}")

        return nan_exists

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update learning rate according to schedule
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]

            with th.no_grad():
                # Compute the next Q-values using the target network
                next_q_values = self.q_net_target(replay_data.next_observations)
                # Follow greedy policy: use the one with the highest value
                next_q_values, _ = next_q_values.max(dim=1)
                # Avoid potential broadcast issue
                next_q_values = next_q_values.reshape(-1, 1)
                # 1-step TD target
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            # Get current Q-values estimates
            current_q_values = self.q_net(replay_data.observations)

            # Retrieve the q-values for the actions from the replay buffer
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            # Compute Huber loss (less sensitive to outliers)
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            if th.isnan(loss).any() or th.isinf(loss).any():
                Logger.Warn('Calculated a loss   with nan value ({}) or inf value ({}). Skipping this batch.'
                            .format(th.isnan(loss).any(), th.isinf(loss).any()))
                self.log_if_tensor_is_not_finite(replay_data.next_observations, 'replay_data.next_observations')
                self.log_if_tensor_is_not_finite(replay_data.observations, 'replay_data.observations')
                self.log_if_tensor_is_not_finite(current_q_values, 'current_q_values')
                self.log_if_tensor_is_not_finite(next_q_values, 'next_q_values')
                continue
            else:
                if (self.log_if_tensor_is_not_finite(replay_data.next_observations, 'replay_data.next_observations')
                        or self.log_if_tensor_is_not_finite(replay_data.observations, 'replay_data.observations')
                        or self.log_if_tensor_is_not_finite(current_q_values, 'current_q_values')
                        or self.log_if_tensor_is_not_finite(next_q_values, 'next_q_values')):
                    raise ValueError('NaNs detected in one of the tensors although loss is finite.')
            losses.append(loss.item())

            # Optimize the policy
            self.policy.optimizer.zero_grad()
            loss.backward()
            # Clip gradient norm
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            nan_exists = self.check_batchnorm_nans(self.q_net_target, 'train')
            if nan_exists:
                print('')
                raise ValueError('NaNs detected in BatchNorm layers during training. Try reducing gamma or tau.')

        # Increase update counter
        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


    def inference(self,
                  total_timesteps: int,
                  train_freq: TrainFreq,
                  callback: MaybeCallback = None,
                  use_random_walk: bool = False,
                  log_interval: int = 4,
                  tb_log_name: str = "run",
                  reset_num_timesteps: bool = False,
                  progress_bar: bool = False
                  ):
        """
         Has the same logic of learn, while commenting out Train related logic
        """
        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        # callback.on_training_start(locals(), globals())

        assert self.env is not None, "You must set the environment before calling learn()"
        assert isinstance(train_freq, TrainFreq)  # check done in _setup_learn()

        while self.num_timesteps < total_timesteps:
            rollout = self.collect_rollouts_inference(
                self.env,
                train_freq=train_freq,
                action_noise=self.action_noise,
                callback=callback,
                learning_starts=self.learning_starts,
                replay_buffer=self.replay_buffer,
                log_interval=log_interval,
                use_random_walk=use_random_walk
            )

            if rollout.n_episodes >= 1:
                break
            # if not rollout.continue_training:
            #     break

            # if self.num_timesteps > 0 and self.num_timesteps > self.learning_starts:
            #     # If no `gradient_steps` is specified,
            #     # do as many gradients steps as steps performed during the rollout
            #     gradient_steps = self.gradient_steps if self.gradient_steps >= 0 else rollout.episode_timesteps
            #     # Special case when the user passes `gradient_steps=0`
            #     if gradient_steps > 0:
            #         self.train(batch_size=self.batch_size, gradient_steps=gradient_steps)

        # callback.on_training_end()

        return self

    def collect_rollouts_inference(
        self,
        env: VecEnv,
        callback: BaseCallback,
        train_freq: TrainFreq,
        replay_buffer: ReplayBuffer,
        action_noise = None,
        learning_starts: int = 0,
        log_interval: Optional[int] = None,
        use_random_walk: bool = False,
    ) -> RolloutReturn:
        """
        Has the same logic of collect_rollouts, while commenting out Train related logic
        Add 'use_random_walk' to make only inference steps fully deterministic or fully random
        """
        # make Network to only inference mode
        if use_random_walk:
            self.exploration_rate = 1
        else:
            self.exploration_rate = 0

        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        num_collected_steps, num_collected_episodes = 0, 0

        assert isinstance(env, VecEnv), "You must pass a VecEnv"
        assert train_freq.frequency > 0, "Should at least collect one step or episode."

        if env.num_envs > 1:
            assert train_freq.unit == TrainFrequencyUnit.STEP, "You must use only one env when doing episodic training."

        if self.use_sde:
            self.actor.reset_noise(env.num_envs)

        callback.on_rollout_start()
        continue_training = True
        while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
            if self.use_sde and self.sde_sample_freq > 0 and num_collected_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.actor.reset_noise(env.num_envs)

            # Select action randomly or according to policy
            actions, buffer_actions = self._sample_action(0, action_noise, env.num_envs)

            # Rescale and perform action
            new_obs, rewards, dones, infos = env.step(actions)

            self.num_timesteps += env.num_envs
            num_collected_steps += 1

            # Give access to local variables
            callback.update_locals(locals())
            # Only stop training if return value is False, not when it is None.
            if not callback.on_step():
                return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training=False)

            # self._update_info_buffer(infos, dones)

            # self._store_transition(replay_buffer, buffer_actions, new_obs, rewards, dones, infos)  # type: ignore[arg-type]

            # self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)

            # self._on_step()

            for idx, done in enumerate(dones):
                if done:
                    # Update stats
                    num_collected_episodes += 1
                    self._episode_num += 1

                    if action_noise is not None:
                        kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
                        action_noise.reset(**kwargs)

                    # Log training infos
                    if log_interval is not None and self._episode_num % log_interval == 0:
                        self._dump_logs()
        callback.on_rollout_end()

        return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training)

