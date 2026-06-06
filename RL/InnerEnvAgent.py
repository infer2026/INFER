from __future__ import annotations

import signal
import threading
# import threading
from datetime import datetime
from contextlib import contextmanager
from os import path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.utils.rnn as rnn
from torch import Tensor

from Properties import Properties

from RL.Env.ExploreKitInnerEnv import ExploreKitInnerEnv, DatasetWithIndexAndSelectedCols
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.Env.FeaturesCache.DatasetScoreCache import DatasetScoreCache
from RL.MemoryReplay import (EpisodeBuffer, Transition, HybridReplayBuffer)
from RL.PlotUtils import plot
from RL.AgentUtils import *
from RL.logs.ExploreKitEnvLogger import BaseLogger

torch.set_float32_matmul_precision('high')

# Q_network
class Q_net(nn.Module):
    def __init__(self, state_space=None,
                 action_space=None):
        super(Q_net, self).__init__()

        # space size check
        assert state_space is not None, "None state_space input: state_space should be selected."
        assert action_space is not None, "None action_space input: action_space should be selected."

        self.hidden_space = 256
        self.state_space = state_space
        self.action_space = action_space

        dropout_prob = 0.5

        self.Linear1 = nn.Linear(self.state_space, self.hidden_space)
        # self.dropout1 = nn.Dropout(p=dropout_prob)
        self.Linear12 = nn.Linear(self.hidden_space, self.hidden_space)
        # self.dropout12 = nn.Dropout(p=dropout_prob)
        # self.Linear13 = nn.Linear(self.hidden_space, self.hidden_space)
        # self.dropout13 = nn.Dropout(p=dropout_prob)
        self.lstm = nn.LSTM(self.hidden_space,self.hidden_space, bidirectional=False,
                            num_layers=1, batch_first=True) #, dropout=dropout_prob)
        self.Linear2 = nn.Linear(self.hidden_space, self.action_space)

    def forward(self, x, h, c, episode_lengths: Tensor = None):
        x = F.relu(self.Linear1(x))
        # x = self.dropout1(x)
        x = F.relu(self.Linear12(x))
        # x = self.dropout12(x)
        # x = F.relu(self.Linear13(x))
        # x = self.dropout13(x)
        if episode_lengths is None:
            x, (new_h, new_c) = self.lstm(x, (h, c))
        else:
            context_length = x.size(1)
            packed_sequence = rnn.pack_padded_sequence(x, episode_lengths, batch_first=True, enforce_sorted=False)
            packed_output, (new_h, new_c) = self.lstm(packed_sequence, (h, c))
            x, _ = rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=context_length)
        x = self.Linear2(x)
        return x, new_h, new_c

    @contextmanager
    def evaluating(self):
        '''Temporarily switch to evaluation mode.'''
        is_train = self.training
        try:
            self.eval()
            yield self
        finally:
            if is_train:
                self.train()

    def sample_action(self, obs, h, c, epsilon, available_actions: np.ndarray, training=True, use_random_walk=False):
        with self.evaluating():
            with torch.no_grad():
                if training:
                    output = self.forward(obs, h, c)
                    if random.random() < epsilon:
                        indices = np.where(available_actions == 1)[0]
                        random_action = np.random.choice(indices)
                        return random_action, output[1], output[2]
                    else:
                        out = output[0][0, 0]
                        if out.is_cuda:
                            out_np = out.cpu().numpy()
                        else:
                            out_np = out.numpy()
                        out_np = out_np.copy()
                        out_np[available_actions != 1] = -np.inf
                        return int(out_np.argmax()), output[1], output[2]
                else:
                    output = self.forward(obs, h, c)
                    if use_random_walk:
                        indices = np.where(available_actions == 1)[0]
                        random_action = np.random.choice(indices)
                        return random_action, output[1], output[2]
                    else:
                        probs = torch.softmax(output[0], dim=-1)[0, 0]
                        avail = torch.as_tensor(available_actions, dtype=probs.dtype, device=probs.device)
                        probs = probs * avail
                        if probs.sum() <= 0:
                            indices = np.where(available_actions == 1)[0]
                            return int(np.random.choice(indices)), output[1], output[2]
                        action = int(torch.multinomial(probs, num_samples=1).item())
                        return action, output[1], output[2]
    
    def init_hidden_state(self, batch_size_hs, training: bool, device=None):
        dev = device if device is not None else next(self.parameters()).device
        hs = self.hidden_space
        if training is True:
            return (torch.zeros([1, batch_size_hs, hs], device=dev),
                    torch.zeros([1, batch_size_hs, hs], device=dev))
        return (torch.zeros([1, 1, hs], device=dev),
                torch.zeros([1, 1, hs], device=dev))


# Env parameters
model_name = "DRQN_InnerAgent"
env_name = "Ekpy"
seed = 1
parentbase_features_path = "runs/FeaturesCache/parentbase_features.cache"
inbetween_features_path = "runs/FeaturesCache/inbetween_features.cache"
dataset_scores_cache_folder = "runs/FeaturesCache/"

# default `log_dir` is "runs" - we'll be more specific here
# writer = SummaryWriter('runs/'+env_name+"_"+model_name+"_"+exp_num)


class InnerEnvWrapper:
    # region Set parameters
    batch_size = 64
    learning_rate = 1e-3
    gamma = 0.99
    min_epi_num = 256   # Start moment to train the Q network
    episodes = 100_000
    print_per_iter = 20
    checkpoint_per_iter = 1_000
    target_update_period = 4
    eps_start = 0.9
    eps_end = 0.005
    eps_decay = np.round(np.power(eps_end/eps_start, 1/episodes), 6) #0.99999
    tau = 1e-2
    max_step = 10
    losses_sma_windows_size = 50
    reward_sma_windows_size = 100

    # DRQN param
    random_update = True    # If you want to do random update instead of sequential update
    lookup_step = 20    # If you want to do random update instead of sequential update
    buffer_size = 5000
    max_epi_step = max_step
    train_net_interval = 4
    # endregion

    def __init__(self, datasets: list[Dataset], dataset_based_feature_cache: DatasetBasedFeatureCache,
                 logs_folder: str, env_logger: BaseLogger, optional_model_parameters_filepath: str = None):
        self.device = resolve_rl_device()
        self.model_name = f'{model_name}_{self.device.type}'
        # Synchronization
        # self._inner_env_lock = threading.Lock()
        ###
        self.logs_folder = logs_folder
        self.checkpoint_filepath = path.join(self.logs_folder,
                                             f"{self.model_name}_{get_guid_from_log_folder(self.logs_folder)}_checkpoint.pth")
        if optional_model_parameters_filepath is None:
            self.model_weights_filepath =  path.join(self.logs_folder,
                                             f"{self.model_name}_{get_guid_from_log_folder(self.logs_folder)}_weights.pth")
        else:
            self.model_weights_filepath = optional_model_parameters_filepath

        # Set gym environment
        self.env = env = ExploreKitInnerEnv(datasets, env_logger,
                                            parentbase_features_path, inbetween_features_path, dataset_based_feature_cache,
                                            DatasetScoreCache(dataset_scores_cache_folder, datasets))

        # Set the seed
        np.random.seed(seed)
        random.seed(seed)
        seed_torch(seed)
        # env.seed(seed)

        # Create Q functions
        self.Q = Q_net(state_space=env.get_observation_space(), action_space=env.get_action_space()).to(self.device)
        self.Q_target = Q_net(state_space=env.get_observation_space(), action_space=env.get_action_space()).to(self.device)
        # Set optimizer
        self.optimizer = optim.Adam(self.Q.parameters(), lr=self.learning_rate)
        print(f'{self.checkpoint_filepath=}')
        print(f'{self.model_weights_filepath=}')
        checkpoint_dict = load_checkpoint(self.checkpoint_filepath, self.device)
        if checkpoint_dict is not None:
            print(f'{self.model_name}: Using existing checkpoint')
            self.epsilon = checkpoint_dict.epsilon_decay
            self.epoch = checkpoint_dict.epoch
            if (checkpoint_dict.model is not None) and (len(checkpoint_dict.model) != 0):
                self.Q.load_checkpoint_dict(checkpoint_dict.model)
                self.optimizer.load_state_dict(checkpoint_dict.optimizer)
            elif isfile(self.model_weights_filepath):
                model_weights = deserialize_obj_if_exists(self.model_weights_filepath, model_weights_checkpoint, self.device)
                self.Q.load_state_dict(model_weights.model_dict)
                self.optimizer.load_state_dict(model_weights.optimizer_dict)
            # statistics
            self.episode_number = checkpoint_dict.episode_number
            self.episode_reward = checkpoint_dict.rewards
            self.episode_loss = checkpoint_dict.losses
        else:
            if isfile(self.model_weights_filepath):
                model_weights = deserialize_obj_if_exists(self.model_weights_filepath, model_weights_checkpoint, self.device)
                if model_weights is not None:
                    print(f'{self.model_name}: Using existing weights without existing checkpoint (from optional weights)')
                    self.Q.load_state_dict(model_weights.model_dict)
                    self.optimizer.load_state_dict(model_weights.optimizer_dict)
                else:
                    print(f'{self.model_name}: Using new weights for network')
            self.epoch = 0
            self.epsilon = self.eps_start
            # statistics
            self.episode_number = []
            self.episode_reward = []
            self.episode_loss = [0.0]

        self.Q_target.load_state_dict(self.Q.state_dict())

        self.global_step = 0

        self.episode_memory = HybridReplayBuffer(buffer_size=self.buffer_size,
                                                 max_episode_length=self.max_epi_step + 1,
                                                 batch_size=self.batch_size,
                                                 env_obs_size=self.env.get_observation_space(),
                                                 priority_ratio_of_batch_size=0.2)
        # self.episode_memory = ReplayBufferPaddedEpisodes(buffer_size=self.buffer_size,
        #                                                  max_episode_length=self.max_epi_step + 1,
        #                                                  batch_size=int(3 * self.batch_size / 4),
        #                                                  env_obs_size=self.env.get_observation_space())
        #
        # self.prioritized_episode_memory = PriorityReplayBufferPaddedEpisodes(buffer_size=self.buffer_size,
        #                                                          max_episode_length=self.max_epi_step + 1,
        #                                                          batch_size=int(self.batch_size / 4),
        #                                                          env_obs_size=self.env.get_observation_space())

        self.losses_sma = SimpleMovingAverage(window_size=self.losses_sma_windows_size)
        self.reward_sma = SimpleMovingAverage(window_size=self.reward_sma_windows_size)

        # Stop gracefully
        self._running = True

        # signal handlers can only be registered from the main thread; skip when
        # this wrapper is constructed inside a worker thread (e.g. parallel inference).
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, lambda sig, frame: self.stop('Signal'))

        print(f'{self.model_name=},{self.batch_size=},{self.learning_rate=},{self.gamma=},'
              f'{self.min_epi_num=},{self.episodes=},{self.print_per_iter=},{self.target_update_period=},'
              f'{self.train_net_interval=},{self.eps_start=},{self.eps_end=},{self.eps_decay=},{self.tau=},{self.max_step=},')

    def stop(self, reason: str):
        if self._running:
            self._running = False

        print('Stopping. reason: ' + reason)


    # returns relative error reduction (reward), new generated feature and score (AUC) with new feature.
    def inference(self, selected_dataset_and_columns: DatasetWithIndexAndSelectedCols, use_random_walk=False) -> (float, pd.Series, float):
        with self.env.logger.logger_eval_mode_context(): #, self._inner_env_lock:
            s = self.env.reset(selected_dataset_and_columns)
            obs = s
            self.Q_target.eval()
            h, c = self.Q.init_hidden_state(batch_size_hs=1, training=False, device=self.device)

            for t in range(self.max_step):
                available_actions = self.env.get_available_actions_vector()
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
                a, h, c = self.Q.sample_action(obs_tensor, h, c, 0, available_actions=available_actions,
                                               training=False, use_random_walk=use_random_walk)

                # Do action
                s_prime, r, done, partially_done = self.env.step(a)
                obs = s_prime

                MAX_SCORE = 100
                """
                baseline ERR = (1 - baseline ACC), new ERR = (1 - new ACC),
                relative err reduction: (baseline ERR - new ERR)/(baseline ERR)=(new ACC - baseline ACC)/(baseline ERR)
                baseline ACC: 96%, new ACC: 98%,             
                relative err reduction: (0.98 - 0.96)/0.04 = 0.02/0.04 = 0.5
                baseline ACC: 96%, new ACC: 99%,             
                relative err reduction: (0.99 - 0.96)/0.04 = 0.03/0.04 = 0.75
                baseline ACC: 96%, new ACC: 100%, 
                relative err reduction: (1.0 - 0.96)/0.04 = 0.04/0.04 = 1
                """
                if done:
                    score = self.env.dataset_score_cache.get_score(self.env.current_dataset,
                                                                   self.env.current_dataset.df,
                                                                   selected_dataset_and_columns.extra_features)
                    baseline_error = 1 - score
                    new_error = 1 - (score + self.env.last_improve_delta)
                    if new_error < 1e-6:
                        Logger.Warn('Found zero new_error for dataset: {}, baseline_error: {}, new_error: {}, feature: {}'
                                    .format(self.env.current_dataset.name, baseline_error, new_error, self.env.selected_features[0].name))
                        relative_error_reduction = 1.0
                    elif baseline_error < 1e-6:
                        Logger.Warn('Found zero baseline_error for dataset: {}, baseline_error: {}, new_error: {}, feature: {}'
                                    .format(self.env.current_dataset.name, baseline_error, new_error, self.env.selected_features[0].name))
                        relative_error_reduction = 1.0
                    else:
                        relative_error_reduction = (baseline_error - new_error) / baseline_error # between 0 and 1
                    relative_error_reduction = (100 * np.clip(relative_error_reduction , 0, MAX_SCORE) +
                                                5 * np.sign(relative_error_reduction))
                    return (relative_error_reduction, self.env.selected_features[0], score)

            raise Exception("Code shouldn't reach here")

    def train(self, current_epochs_limit:int = None):
        score = 0
        score_sum = 0
        current_epochs_counter = 0
        if current_epochs_limit is None:
            current_epochs_limit = self.episodes

        self.Q_target.train()
        self.Q.train()

        while (self.epoch < self.episodes) and (current_epochs_counter < current_epochs_limit):
            if not self._running:
                break
            s = self.env.reset()
            obs = s
            done = False

            episode_record = EpisodeBuffer()
            h, c = self.Q.init_hidden_state(batch_size_hs=self.batch_size, training=False, device=self.device)

            for t in range(self.max_step):
                available_actions_vec = self.env.get_available_actions_vector()
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
                a, h, c = self.Q.sample_action(obs_tensor, h, c,
                                               self.epsilon, available_actions_vec, training=True)

                # Do action
                s_prime, r, done, partially_done = self.env.step(a)
                obs_prime = s_prime

                # make data

                if partially_done:
                    partial_episode_record = episode_record.copy()
                    partial_episode_record.put(Transition(obs, a, obs_prime, r/100.0, True))
                    # if self.env.is_improving_ending: # put only records that improved the dataset's prediction
                    self.episode_memory.put(partial_episode_record, self.env.last_improve_delta)

                episode_record.put(Transition(obs, a, obs_prime, r/100.0, done))

                obs = obs_prime

                score += r
                score_sum += r

                if (len(self.episode_memory) >= self.min_epi_num
                        and (self.global_step % self.train_net_interval == 0)):
                    loss = self.train_net(batch_size=self.batch_size)
                    self.losses_sma.add_value(loss.item())

                    if (self.global_step+1) % self.target_update_period == 0:
                        # Q_target.load_state_dict(Q.state_dict()) <- navie update
                        for target_param, local_param in zip(self.Q_target.parameters(), self.Q.parameters()): # <- soft update
                            target_param.data.copy_(self.tau*local_param.data + (1.0 - self.tau)*target_param.data)
                self.global_step += 1
                if done:
                    break
            
            self.episode_loss.append(self.losses_sma.get_moving_average())
            self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)
            self.reward_sma.add_value(score)

            if (self.epoch % self.print_per_iter == 0) and (self.epoch != 0):
                self.episode_number.append(self.epoch)
                self.episode_reward.append(score_sum/self.print_per_iter)
                # self.episode_avg_reward.append(self.reward_sma.get_moving_average())
                ram_status = format_process_ram_status()
                print("Agent:{}, n_episode: {}, score: {:.1f}, n_buffer: {}, eps: {:.1f}%, loss: {} | {}".format(
                    self.model_name, self.epoch, score_sum/self.print_per_iter, len(self.episode_memory), self.epsilon*100, self.episode_loss[-1], ram_status))
                score_sum = 0.0

            if (self.epoch % self.checkpoint_per_iter == 0) and (self.epoch != 0):
                save_checkpoint(
                    model_checkpoint({}, {}, self.epoch, self.epsilon,
                                     False, self.episode_number, self.episode_reward, self.episode_loss),
                    self.checkpoint_filepath)
                serialize_obj(self.model_weights_filepath,
                              model_weights_checkpoint(model_dict=self.Q.state_dict(),optimizer_dict=self.optimizer.state_dict()))
                if self.epoch % (self.checkpoint_per_iter * 10) == 0:
                    self.env.checkpoint()

            # Log the reward
            # writer.add_scalar('Rewards per episodes', score, i)
            score = 0
            self.epoch += 1
            current_epochs_counter += 1

    def train_net(self, batch_size=1):
        observations, actions, rewards, next_observations, dones, seq_len = self.episode_memory.sample()

        observations = torch.from_numpy(observations).to(self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_observations = torch.from_numpy(next_observations).to(self.device)
        dones = torch.as_tensor(dones, dtype=torch.long, device=self.device)

        h_target, c_target = self.Q_target.init_hidden_state(
            batch_size_hs=batch_size, training=True, device=self.device)
        q_target, _, _ = self.Q_target(next_observations, h_target, c_target, episode_lengths=seq_len)
        q_target_max = q_target.max(2)[0].detach()
        targets = rewards + self.gamma * q_target_max * (1 - dones)

        h, c = self.Q.init_hidden_state(batch_size_hs=batch_size, training=True, device=self.device)
        q_out, _, _ = self.Q(observations, h, c)
        q_a = q_out.gather(2, actions.unsqueeze(2)).squeeze()

        # targets = targets[:, -1]
        # q_a = q_a[:, -1, :]

        # Multiply Importance Sampling weights to loss
        loss = F.smooth_l1_loss(q_a, targets)
        # loss = F.mse_loss(q_a, targets)

        # Update Network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def close(self):
        # trim first losses
        losses = self.episode_loss[10:]
        loss_ylim = np.nanmean(np.asarray(losses, dtype=np.float64))
        if np.isfinite(loss_ylim) and loss_ylim > 0:
            loss_ylim = (0, 3 * loss_ylim)
        else:
            loss_ylim = None
        title = f'model_name={self.model_name!r}'
        params = (f'gamma={self.gamma}, batchSize={self.batch_size}, epsDecay={self.eps_decay}, \n'
                  f'targetUpdatePeriod={self.target_update_period}, bufferSize={self.buffer_size}')
        plot(self.episode_number, self.episode_reward, 'Episode', 'Reward',
             file_prefix=title, title= params, folder_to_save=self.logs_folder)
        plot(list(range(len(losses))), losses, 'Step', 'Loss',
             file_prefix='loss_'+self.model_name, title='loss', folder_to_save=self.logs_folder, legends=None,
             xlim=None, ylim=loss_ylim)
        # plot(self.episode_number, self.episode_avg_reward, 'Episode', 'Average reward',
        #      '', params, None)
        self.env.close()
        finished_gracefully = self._running
        save_checkpoint(
            model_checkpoint({}, {}, self.epoch, self.epsilon,
                             finished_gracefully, self.episode_number, self.episode_reward, self.episode_loss),
            self.checkpoint_filepath
        )
        serialize_obj(self.model_weights_filepath,
                      model_weights_checkpoint(model_dict=self.Q_target.state_dict(), optimizer_dict=self.optimizer.state_dict())
        )
