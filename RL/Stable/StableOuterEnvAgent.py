import os
import random
import signal
import threading
from collections.abc import Callable
from os import path
from os.path import isfile
from typing import Optional

import numpy as np
import torch
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, EventCallback, BaseCallback
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.vec_env import SubprocVecEnv

from Data.Dataset import Dataset
from RL.AgentUtils import SimpleMovingAverage, save_checkpoint, model_checkpoint, seed_torch, load_checkpoint, \
    get_guid_from_log_folder, format_process_ram_status
from RL.DatasetUtils import get_train_datasets_from_arg
from RL.Env.Environment import Environment
from RL.Env.ExploreKitOuterEnv import ExploreKitOuterEnv
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.PlotUtils import plot
from RL.Stable.StableAgentModelFactory import PPOFactory, DQNFactory
from RL.logs.ExploreKitEnvLogger import BaseLogger

torch.set_float32_matmul_precision('high')

# Env parameters
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_factory = PPOFactory()
model_name = f"{model_factory.get_name()}_StableOuterAgent_{device}"
# torch.autograd.set_detect_anomaly(True)

seed = 1
# model_parameters_filepath = f"runs/weights/{model_name}.pth"
# checkpoint_filepath = f"runs/weights/{model_name}_checkpoint.pth"

class QNetWrapper:
    def __init__(self, original_q_net, env):
        self.original_q_net_forward = original_q_net.forward
        self.env = env
        self._inference_mode = False  # choose step stochastically

    def forward(self, obs):
        if obs.shape[0] == 1:
            q_values = self.original_q_net_forward(obs)
            available_actions = self.env.get_available_actions_vector()
            if not self._inference_mode:
                q_values[0, available_actions != 1] = -np.inf
            else:
                temperature = 0.3  # Lower temperature -> more greedy
                valid = np.flatnonzero(available_actions == 1)
                q_values[0, available_actions != 1] = -np.inf
                probs = torch.softmax(q_values / temperature, dim=-1)
                if len(valid) == 0 or not torch.isfinite(probs).all() or probs.sum() <= 0:
                    print("Warning: invalid outer action probabilities; sampling uniformly over valid actions")
                    action = int(np.random.choice(valid)) if len(valid) else 0
                    chosen_value = 0.0
                else:
                    action = int(torch.multinomial(probs, num_samples=1).item())
                    chosen_value = probs[0, action].item()
                q_values[0, :] = -np.inf
                q_values[0, action] = chosen_value
            return q_values
        else:
            q_values = self.original_q_net_forward(obs)
            return q_values

    def set_inference_mode(self, inference_mode: bool):
        self._inference_mode = inference_mode


class StableOuterEnvAgent(Environment):
    # region Set parameters
    batch_size = 128
    learning_rate = 3e-4
    gamma = 0.99
    buffer_len = int(100000)
    min_epi_num = 256  # Start moment to train the Q network
    episodes = 15_000
    print_per_iter = 5
    checkpoint_per_iter = 1_000
    target_update_period = 4  # check Fujimoto
    eps_start = 0.9
    eps_end = 0.005
    eps_decay = np.round(np.power(eps_end / eps_start, 1 / episodes), 6)  # 0.99995
    tau = 1e-2
    max_step = 4 * 5
    buffer_size = 3000
    # endregion

    def __init__(self, innerEnvAgent: InnerEnvWrapper, datasets: list[Dataset], dataset_based_cache: DatasetBasedFeatureCache,
                 logs_folder: str, env_logger: BaseLogger, auc_logger: BaseLogger, optional_model_parameters_filepath: str = None):
        self.logs_folder = logs_folder
        self.checkpoint_filepath = path.join(self.logs_folder,
                                             f"{model_name}_{get_guid_from_log_folder(self.logs_folder)}_checkpoint.pth")
        if optional_model_parameters_filepath is None:
            self.model_weights_filepath =  path.join(self.logs_folder,
                                             f"{model_name}_{get_guid_from_log_folder(self.logs_folder)}_weights.pth")
        else:
            self.model_weights_filepath = optional_model_parameters_filepath
        # Set gym environment
        datasets = {dataset.name: dataset for dataset in datasets}
        self.dataset_names = list(datasets.keys())

        self.env = ExploreKitOuterEnv(innerEnvAgent, datasets, 4, env_logger, auc_logger, dataset_based_cache)
        env = self.env
        # def make_env(id: str, log_folder_path: str):
        #     def _init():
        #         outer_env_logger = EKStreamLogger(log_folder_path, 'outer_'+ id)
        #         inner_env_logger = EKStreamLogger(log_folder_path, 'inner_' + id)
        #         auc_logger = EKStreamLogger(log_folder_path, 'auc_' + id)
        #         datasets_arg = get_train_datasets_from_arg(True)
        #         datasets_arg_dict = {dataset.name: dataset for dataset in datasets_arg}
        #         inner_agent = InnerEnvWrapper(datasets_arg, dataset_based_cache, log_folder_path, inner_env_logger)
        #         return ExploreKitOuterEnv(inner_agent, datasets_arg_dict, 4, outer_env_logger, auc_logger, dataset_based_cache)
        #     return _init
        # self.env = SubprocVecEnv([make_env(str(i), logs_folder) for i in range(4)])
        # env = self.env

        # check_env(env, warn=True, skip_render_check=True)

        # self.model = PPO(CustomActorCriticPolicy, env, n_steps=64, policy_kwargs={'env': env})
        self.model = model_factory.get_class(env)

        # self._q_net_wrapper = QNetWrapper(self.model.policy.q_net, env)
        # self.model.policy.q_net.forward = self._q_net_wrapper.forward
        # self._q_net_target_wrapper = QNetWrapper(self.model.policy.q_net_target, env)
        # self.model.policy.q_net_target.forward = self._q_net_target_wrapper.forward

        # Set the seed
        np.random.seed(seed)
        random.seed(seed)
        seed_torch(seed)

        # optional_model_parameters_filepath = model_parameters_filepath if optional_model_parameters_filepath is None \
        #     else optional_model_parameters_filepath
        checkpoint_dict = load_checkpoint(self.checkpoint_filepath, device)
        if (checkpoint_dict is not None) and (not checkpoint_dict.finished):
            print(f'{model_name}: Using checkpoint for network')
            self.current_epoch = checkpoint_dict.epoch + 1
            self.episode_number = checkpoint_dict.episode_number
            self.episode_reward = checkpoint_dict.rewards
            self.episode_loss = checkpoint_dict.losses
        else:
            self.current_epoch = 0
            self.episode_number = []
            self.episode_reward = []
            self.episode_loss = [0.0]

        if isfile(self.model_weights_filepath):
            print(f'{model_name}: Using existing weights for network')
            self.model.set_parameters(self.model_weights_filepath)

        # region statistics
        self.epoch_reward = 0
        self.accumulated_rewards = 0
        #endregion

        self.loss_sma = SimpleMovingAverage(window_size=30)
        self.reward_sma = SimpleMovingAverage(window_size=30)

        self._running = True
        # signal handlers can only be registered from the main thread; skip when
        # this agent is constructed inside a worker thread (e.g. parallel inference).
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, lambda sig, frame: self.stop('Signal'))

        print(f'{model_name=},{self.batch_size=},{self.learning_rate=},{self.gamma=},'
              f'{self.min_epi_num=},{self.episodes=},{self.print_per_iter=},{self.target_update_period=},'
              f'{self.eps_start=},{self.eps_end=},{self.eps_decay=},{self.tau=},{self.max_step=},')

    def inference(self, number_of_experiments: int, use_full_random: bool = False):
        # self._q_net_wrapper.set_inference_mode(True)
        # self._q_net_target_wrapper.set_inference_mode(True)

        self.env.use_inner_env_random_walk = use_full_random

        env = self.model.get_env()
        max_num_of_tries = int(number_of_experiments * 1.5)

        for dataset_name in self.env.datasets.keys():
            print(f'{"-" * 30}')
            successful_experiments = 0

            for i in range(max_num_of_tries):
                step_event = EveryStepEvent(on_step_custom_callback=self._on_step, on_train_end_custom_callback=self._on_train,
                                            on_train_start_custom_callback=self._on_start)
                train_freq = TrainFreq(1, TrainFrequencyUnit.EPISODE)
                print(f'Dataset name: {dataset_name}, experiment: {successful_experiments+1}/{number_of_experiments}')

                env.set_options({'selected_dataset_name': dataset_name})
                self.model._last_obs = env.reset()
                # step_event.init_callback(self.model)
                # self.model._setup_learn(1_000, step_event, True)
                # rollout_return = self.model.collect_rollouts(env, callback=step_event, train_freq=train_freq, replay_buffer=self.model.replay_buffer,
                #                                              action_noise=None )
                try:
                    self.model.inference(1_000, train_freq, step_event, use_random_walk=use_full_random)
                except Exception as e:
                    print(f'Error while inference: {e}')
                    continue

                if len(self.env.generated_features_names) == self.env.NUM_OF_NEW_FEATURES:
                    os.makedirs(self.logs_folder, exist_ok=True)
                    self.env.temp_previous_dataset.df.to_pickle(f'{self.logs_folder}/gen_{dataset_name}_{successful_experiments}.pkl')
                    successful_experiments += 1
                if successful_experiments == number_of_experiments:
                    break
            if successful_experiments != number_of_experiments:
                print(f'Warning: failed to get {number_of_experiments} successful results for {dataset_name}')

    def stop(self, reason: str):
        if self._running:
            self._running = False

        print('Stopping. reason: ' + reason)

    def train(self, current_epochs_limit: int = None):
        if current_epochs_limit is None:
            if self.current_epoch >= self.episodes:
                return
            current_epochs_limit = self.episodes - self.current_epoch

        step_event = EveryStepEvent(on_step_custom_callback=self._on_step, on_train_end_custom_callback=self._on_train,
                                    on_train_start_custom_callback=self._on_start)
        epoch_event = EveryEpochEvent(self.env, self._on_epoch, current_epochs_limit)
        # total_timesteps and num_timesteps determines the fraction of progress of the learning.
        # we don't want the fraction to go from 1 to 0 in single model.learn
        # but slowly during the multiple calls to train.
        # The limit comes from the event callback
        self.model.learn(total_timesteps=self.episodes * 20, callback=[epoch_event, step_event], reset_num_timesteps=True)

    def _on_start(self):
        self.model.num_timesteps = self.current_epoch * 20

    def _on_step(self, locals: dict, globals: dict):
        self.epoch_reward += locals['rewards'][0]

    def _on_train(self, locals: dict, globals: dict):
        if 'train/loss' in locals['self'].logger.name_to_value:
            loss = locals['self'].logger.name_to_value['train/loss']
            mean_loss = self.loss_sma.add_and_get_moving_average(loss)
            self.episode_loss.append(mean_loss)

    def _on_epoch(self, locals: dict, globals: dict):
        self.reward_sma.add_value(self.epoch_reward)
        self.accumulated_rewards += self.epoch_reward
        self.epoch_reward = 0

        if (self.current_epoch % self.print_per_iter == 0) and (self.current_epoch != 0):
            self.episode_number.append(self.current_epoch)
            self.episode_reward.append(self.accumulated_rewards / self.print_per_iter)
            ram_status = format_process_ram_status()
            if isinstance(self.model, DQN):
                print("Agent:{}, n_episode: {}, score: {:.1f}, n_buffer: {}, eps: {:.1f}%, loss: {} | {}".format(
                    model_name, self.current_epoch, self.accumulated_rewards / self.print_per_iter,
                    self.model.replay_buffer.size(), self.model.exploration_rate * 100, self.episode_loss[-1], ram_status))
            elif isinstance(self.model, PPO):
                print("Agent:{}, n_episode: {}, score: {:.1f}, n_buffer: {}, loss: {} | {}".format(
                    model_name, self.current_epoch, self.accumulated_rewards / self.print_per_iter,
                    self.model.rollout_buffer.size(), self.episode_loss[-1], ram_status))
            else:
                print("model is not supported: {}".format(type(self.model)))
            self.accumulated_rewards = 0

        if (self.current_epoch % self.checkpoint_per_iter == 0) and (self.current_epoch != 0):
            save_checkpoint(
                model_checkpoint({}, {}, self.current_epoch, self.model.exploration_rate if isinstance(self.model, DQN) else 0.0,
                                 False, self.episode_number, self.episode_reward, self.episode_loss),
                self.checkpoint_filepath)
            exclude_keys = set(self.model.__dict__.keys()) #.difference({'observation_space','action_space'})
            self.model.save(self.model_weights_filepath, exclude=exclude_keys)
            self.env.checkpoint()

        self.current_epoch += 1

    def close(self):
        # trim first losses
        losses = self.episode_loss[10:]
        title = f'{model_name=}'
        params = (f'gamma={self.gamma}, batchSize={self.batch_size}, epsDecay={self.eps_decay}, \n'
                  f'targetUpdatePeriod={self.target_update_period}, bufferSize={self.buffer_size}')
        plot(self.episode_number, self.episode_reward, 'Episode', 'Reward',
             file_prefix=title, title=params, folder_to_save=self.logs_folder)
        plot(list(range(len(losses))), losses, 'Step', 'Loss',
             file_prefix='loss_'+model_name, title='loss', folder_to_save=self.logs_folder, legends=None,
             xlim=None, ylim=(0, 3 * np.mean(losses)))
        self.env.close()
        finished_gracefully = self._running
        save_checkpoint(
            model_checkpoint({}, {}, self.current_epoch, self.model.exploration_rate if isinstance(self.model, DQN) else 0.0,
                             finished_gracefully, self.episode_number, self.episode_reward, self.episode_loss),
            self.checkpoint_filepath
        )
        exclude_keys = set(self.model.__dict__.keys())  # .difference({'observation_space','action_space'})
        self.model.save(path=self.model_weights_filepath, exclude=exclude_keys)

class EveryStepEvent(BaseCallback):
    def __init__(self, on_step_custom_callback: Callable = None, on_train_end_custom_callback: Callable = None,
                 on_train_start_custom_callback: Callable = None):
        super().__init__()
        self.on_step_custom_callback = on_step_custom_callback
        self.on_train_end_custom_callback = on_train_end_custom_callback
        self.on_train_start_custom_callback = on_train_start_custom_callback

    def _on_training_start(self) -> None:
        if self.on_train_start_custom_callback is not None:
            self.on_train_start_custom_callback()

    def _on_step(self) -> bool:
        if self.on_step_custom_callback is not None:
            self.on_step_custom_callback(self.locals, self.globals)
        return True

    def _on_rollout_start(self) -> None:
        """ _on_training_end is called only once after collecting all rollouts.
            But, the train is called more than once - after collecting part of the rollouts.
            So in the begging of rollout collection, if it's not first time collecting,
            then we just trained the model and want to notify it"""
        if ((self.on_train_end_custom_callback is not None) and
            ('self' in self.locals and self.locals['self'].num_timesteps != 0)):
            self.on_train_end_custom_callback(self.locals, self.globals)

    def _on_training_end(self) -> None:
        """ Called only once after all rollouts have been collected.
            But the train itself happen more than one time in the rollout
            collection loop."""
        if self.on_train_end_custom_callback is not None:
            self.on_train_end_custom_callback(self.locals, self.globals)

class EveryEpochEvent(EventCallback):
    def __init__(self, env: ExploreKitOuterEnv, callback: Callable, n_epoch_limit: int = 0, callback_after_eval: Optional[BaseCallback] = None):
        super().__init__(callback_after_eval)

        self.env = env
        self.last_epoch = self.env.global_epoch # because reset() will be called soon and global_epoch incremented
        self.custom_callback = callback
        self.n_epoch_limit = n_epoch_limit if n_epoch_limit != 0 \
                                           else 1_000_000

    def _on_step(self) -> bool:
        if self.last_epoch != self.env.global_epoch:
            self.last_epoch = self.env.global_epoch
            self.custom_callback(self.locals, self.globals)
            if not self._on_event():
                return False
            # condition apply on first epoch and when reaching limit - ignore first epoch by checking after an epoch ends
            if self.last_epoch % self.n_epoch_limit == 0:
                return False
        return True



