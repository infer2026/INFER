import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import TrainFreq, MaybeCallback, TrainFrequencyUnit
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv


class CustomPPO(PPO):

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

        callback.on_training_start(locals(), globals())

        assert self.env is not None
        assert isinstance(train_freq, TrainFreq)  # check done in _setup_learn()

        while self.num_timesteps < total_timesteps:
            continue_training = self.collect_rollouts_inference(
                self.env, callback, train_freq=train_freq, rollout_buffer=self.rollout_buffer,
                n_rollout_steps=self.n_steps, use_random_walk=use_random_walk)

            if not continue_training:
                break

            # iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training infos
            # if log_interval is not None and iteration % log_interval == 0:
            #     assert self.ep_info_buffer is not None
            #     self._dump_logs(iteration)

            # self.train()

        callback.on_training_end()

        return self

    def collect_rollouts_inference(
        self,
        env: VecEnv,
        callback: BaseCallback,
        train_freq: TrainFreq,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
        use_random_walk: bool = False,
    ) -> bool:
        """
        Has the same logic of collect_rollouts, while commenting out Train related logic
        Add 'use_random_walk' to make only inference steps fully deterministic or fully random
        """
        assert self._last_obs is not None, "No previous observation was provided"
        assert (train_freq.frequency > 0) and (train_freq.unit == TrainFrequencyUnit.EPISODE), "The frequency set for training should be greater than 0"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        n_episodes = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        while n_steps < n_rollout_steps and n_episodes < train_freq.frequency:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            if use_random_walk:
                action = env.action_space.sample()
                actions = np.array([action])
            else:
                with th.no_grad():
                    # Convert to pytorch tensor or to TensorDict
                    obs_tensor = obs_as_tensor(self._last_obs, self.device)
                    actions, values, log_probs = self.policy(obs_tensor)
                actions = actions.cpu().numpy()

            # Rescale and perform action
            clipped_actions = actions

            if isinstance(self.action_space, spaces.Box):
                if self.policy.squash_output:
                    # Unscale the actions to match env bounds
                    # if they were previously squashed (scaled in [-1, 1])
                    clipped_actions = self.policy.unscale_action(clipped_actions)
                else:
                    # Otherwise, clip the actions to avoid out of bound error
                    # as we are sampling from an unbounded Gaussian distribution
                    clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            new_obs, rewards, dones, infos = env.step(clipped_actions)

            self.num_timesteps += env.num_envs

            # Give access to local variables
            callback.update_locals(locals())
            if not callback.on_step():
                return False

            # self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                # Reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # Handle timeout by bootstrapping with value function
            # see GitHub issue #633
            for idx, done in enumerate(dones):
                if (
                        done
                        and infos[idx].get("terminal_observation") is not None
                        and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

                if done: n_episodes += 1
            # rollout_buffer.add(
            #     self._last_obs,  # type: ignore[arg-type]
            #     actions,
            #     rewards,
            #     self._last_episode_starts,  # type: ignore[arg-type]
            #     values,
            #     log_probs,
            # )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        # rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.update_locals(locals())

        callback.on_rollout_end()

        if not (n_episodes < train_freq.frequency):
            return False
        return True
