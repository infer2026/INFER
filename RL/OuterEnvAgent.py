from __future__ import annotations

import signal
import threading
from contextlib import contextmanager

import random
from os import path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from Data.Dataset import Dataset

from RL.Env.ExploreKitOuterEnv import ExploreKitOuterEnv
from RL.InnerEnvAgent import InnerEnvWrapper
from RL.Env.FeaturesCache.DatasetBasedFeatureCache import DatasetBasedFeatureCache
from RL.MemoryReplay import MemoryReplayDQN, Transition
from RL.PlotUtils import plot
from RL.AgentUtils import SimpleMovingAverage, load_model_if_path_exists, save_model, \
    load_checkpoint, save_checkpoint, model_checkpoint, get_guid_from_log_folder
from RL.logs.ExploreKitEnvLogger import EKStreamLogger
from Utils.Parallel import ReturnableThread

# torch.autograd.set_detect_anomaly(True)

# Q_network
class Q_net(nn.Module):
    def __init__(self, state_space=None, action_space=None):
        super(Q_net, self).__init__()

        # space size check
        assert state_space is not None, "None state_space input: state_space should be selected."
        assert action_space is not None, "None action_space input: action_space should be selected."
        # Synchronization
        self._network_lock = threading.Lock()
        ###
        self.hidden_space = 256
        self.state_space = state_space
        self.action_space = action_space

        self.Linear1 = nn.Linear(self.state_space, self.hidden_space)
        self.Linear2 = nn.Linear(self.hidden_space, self.hidden_space)
        self.Linear3 = nn.Linear(self.hidden_space, self.action_space)
        self.softplus = nn.Softplus()
        self.activation1 = nn.Softplus()
        self.activation2 = nn.Softplus()

        self.bn1 = nn.BatchNorm1d(self.hidden_space)
        self.bn2 = nn.BatchNorm1d(self.hidden_space)
        self.bn3 = nn.BatchNorm1d(self.action_space)
        # dropout_prob = 0.1
        # self.dropout1 = nn.Dropout(p=dropout_prob)
        # self.dropout2 = nn.Dropout(p=dropout_prob)
        torch.nn.init.kaiming_uniform_(self.Linear1.weight, nonlinearity='leaky_relu')
        torch.nn.init.kaiming_uniform_(self.Linear2.weight, nonlinearity='leaky_relu')
        torch.nn.init.kaiming_uniform_(self.Linear3.weight, nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.Linear1(x)
        x = self.bn1(x)
        x = self.activation1(x)
        # x = F.leaky_relu(x, negative_slope=0.1)

        x = self.Linear2(x)
        x = self.bn2(x)
        x = self.activation2(x)
        # x = F.leaky_relu(x, negative_slope=0.1)

        x = self.Linear3(x)
        x = self.bn3(x)
        x = self.softplus(x)
        return x

    @contextmanager
    def evaluating_mode(self):
        '''Temporarily switch the model to evaluation mode.'''
        is_train = self.training
        try:
            self.eval()
            yield self
        finally:
            if is_train:
                self.train()

    def sample_action(self, obs, epsilon, available_actions: np.ndarray, training=True):
        with self._network_lock:
            with self.evaluating_mode(), torch.no_grad():
                if training:
                    if random.random() < epsilon:
                        indices = np.where(available_actions == 1)[0]
                        random_action = np.random.choice(indices)
                        return random_action
                    else:
                        obs = obs.unsqueeze(0)
                        output = self.forward(obs)
                        output = output.squeeze(0)
                        output[available_actions != 1] = -np.inf
                        return output.argmax().item()
                else:
                    obs = obs.unsqueeze(0)
                    output = self.forward(obs)
                    output = output.squeeze(0)
                    output = torch.softmax(output, dim=-1).cpu()
                    output = output * available_actions
                    action = torch.multinomial(output, num_samples=1).item()
                    return action


def seed_torch(seed):
    torch.manual_seed(seed)
    # torch.use_deterministic_algorithms(True)
    if torch.backends.cudnn.enabled:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


# Env parameters
model_name = "DQN_OuterAgent"
env_name = "Ekpy"
seed = 1
# exp_num = 'SEED'+'_'+str(seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_name += '_' + ('cuda' if torch.cuda.is_available() else 'cpu')
model_parameters_filepath = f"runs/weights/{model_name}_.pth"
# checkpoint_filepath = f"runs/weights/{model_name}_checkpoint.pth"
# dataset_based_features_path = "runs/FeaturesCache/dataset_features.cache"


class OuterEnvAgent:
    # region Set parameters
    batch_size = 128
    learning_rate = 3e-4
    gamma = 0.99
    buffer_len = int(100000)
    min_epi_num = 256  # Start moment to train the Q network
    episodes = 50_000
    print_per_iter = 2
    checkpoint_per_iter = 1_000
    target_update_period = 4 # check Fujimoto
    eps_start = 0.9
    eps_end = 0.005
    eps_decay = np.round(np.power(eps_end/eps_start, 1/episodes), 6) # 0.99995
    tau = 1e-2
    max_step = 4 * 5
    buffer_size = 3000
    # endregion

    def __init__(self, innerEnvAgent: InnerEnvWrapper, datasets: list[Dataset], dataset_based_cache: DatasetBasedFeatureCache,
                 logs_folder: str, model_parameters_filepath2: str = None):
        self.logs_folder = logs_folder
        self.checkpoint_filepath = path.join(self.logs_folder,
                                             f"{model_name}_{get_guid_from_log_folder(self.logs_folder)}.pth")
        # Set gym environment
        datasets = {dataset.name: dataset for dataset in datasets}
        self.dataset_names = list(datasets.keys())
        # self.env = [ExploreKitOuterEnv(innerEnvAgent, datasets, 4,
        #                                     EKStreamLogger(logs_folder, 'outer_'+ds_name),
        #                                     EKStreamLogger(logs_folder, 'auc_'+ds_name),
        #                                     dataset_based_cache)
        #             for ds_name in datasets.keys()]
        # assert len(set(env.get_observation_space() for env in self.env)) == 1, 'All envs must have the same observation space.'
        self.env = ExploreKitOuterEnv(innerEnvAgent, datasets, 4, EKStreamLogger(logs_folder, 'outer'),
                                      EKStreamLogger(logs_folder, 'auc'), dataset_based_cache)
        env = self.env
        # Set the seed
        np.random.seed(seed)
        random.seed(seed)
        seed_torch(seed)
        # env.seed(seed)

        # default `log_dir` is "runs" - we'll be more specific here
        # writer = SummaryWriter('runs/'+env_name+"_"+model_name+"_"+exp_num)

        # Create Q functions
        self.Q = Q_net(state_space=env.get_observation_space(), action_space=env.get_action_space()).to(device)
        self.Q_target = Q_net(state_space=env.get_observation_space(), action_space=env.get_action_space()).to(device)
        # Set optimizer
        self.optimizer = optim.Adam(self.Q.parameters(), lr=self.learning_rate)

        model_parameters_filepath2 = self.checkpoint_filepath if model_parameters_filepath2 is None else model_parameters_filepath2
        state_dict = load_checkpoint(model_parameters_filepath2, device)
        if (state_dict is not None) and (not state_dict.finished):
            print(f'{model_name}: Using existing weights for network')
            self.Q.load_state_dict(state_dict.model)
            self.optimizer.load_state_dict(state_dict.optimizer)
            self.epsilon = state_dict.epsilon_decay
            self.epoch = state_dict.epoch
            # statistics
            self.episode_number = state_dict.episode_number
            self.episode_reward = state_dict.rewards
            self.episode_loss = state_dict.losses
        else:
            model_weights = load_model_if_path_exists(model_parameters_filepath2, device)
            if model_weights is not None:
                print(f'{model_name}: Using existing weights for network (from optional weights)')
                self.Q.load_state_dict(model_weights)
            else:
                print(f'{model_name}: Using new weights for network')
            self.epoch = 0
            self.epsilon = self.eps_start
            # statistics
            self.episode_number = []
            self.episode_reward = []
            self.episode_loss = [0.0]

        self.Q_target.load_state_dict(self.Q.state_dict())

        self.memory_replay = MemoryReplayDQN(capacity=self.buffer_size, batch_size=self.batch_size)
        self.global_step = 0

        self.loss_sma = SimpleMovingAverage(window_size=30)
        self.reward_sma = SimpleMovingAverage(window_size=30)

        self._running = True
        signal.signal(signal.SIGINT, lambda sig, frame: self.stop('Signal'))

        print(f'{model_name=},{self.batch_size=},{self.learning_rate=},{self.gamma=},'
              f'{self.min_epi_num=},{self.episodes=},{self.print_per_iter=},{self.target_update_period=},'
              f'{self.eps_start=},{self.eps_end=},{self.eps_decay=},{self.tau=},{self.max_step=},')

    def stop(self, reason: str):
        if self._running:
            self._running = False

        print('Stopping. reason: ' + reason)

    def inference(self, number_of_experiments: int, use_full_random: bool = False):
        self.Q_target.eval()
        score_sum = 0
        if use_full_random:
            is_training = True
            self.epsilon = 1.0
        else:
            is_training = False
        max_num_of_tries = 15
        for dataset_name in self.env.datasets.keys():
            print(f'{"-" * 30}')
            successful_experiments = 0
            for i in range(max_num_of_tries):
                s = self.env.reset(dataset_name)
                obs = s
                score = 0

                print(f'Dataset name: {dataset_name}, experiment: {successful_experiments+1}/{number_of_experiments}')
                for t in range(self.max_step):
                    available_actions_vec = self.env.get_available_actions_vector()
                    a = self.Q.sample_action(torch.from_numpy(obs).float().to(device), self.epsilon,
                                             available_actions_vec, training=is_training)

                    # Do action
                    s_prime, r, done, partially_done = self.env.step(a)
                    obs_prime = s_prime

                    obs = obs_prime

                    score += r
                    score_sum += r

                    if done:
                        if len(self.env.generated_features_names) == self.env.NUM_OF_NEW_FEATURES:
                            successful_experiments += 1
                        break
                if successful_experiments == number_of_experiments:
                    break
            if successful_experiments != number_of_experiments:
                print(f'Warning: failed to get {number_of_experiments} successful results for {dataset_name}')

    def train(self, current_epochs_limit:int = None):
        score_sum = 0
        current_epochs_counter = 0
        if current_epochs_limit is None:
            current_epochs_limit = self.episodes

        self.Q.train()
        self.Q_target.train()

        while (self.epoch < self.episodes) and (current_epochs_counter < current_epochs_limit):
            if not self._running:
                break
            # threads = [ReturnableThread(self._run_epoch, (env, ds_name), name=ds_name) for env, ds_name in zip(self.env,self.dataset_names)]
            # for thread in threads: thread.start()
            # scores = [thread.join() for thread in threads]
            # score_sum = sum(scores)
            ds_name = self.dataset_names[self.global_step % len(self.dataset_names)]
            score_sum = self._run_epoch(self.env, ds_name)
            if len(self.memory_replay) >= self.min_epi_num:
                loss = self.train_net(device=device)
                mean_loss = self.loss_sma.add_and_get_moving_average(loss.item())
                self.episode_loss.append(mean_loss)

                if (self.global_step+1) % self.target_update_period == 0:
                    # Q_target.load_state_dict(Q.state_dict()) <- navie update
                    for target_param, local_param in zip(self.Q_target.parameters(), self.Q.parameters()): # <- soft update
                        target_param.data.copy_(self.tau*local_param.data + (1.0 - self.tau)*target_param.data)
            self.global_step += 1

            self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)
            self.reward_sma.add_value(score_sum)

            if (self.epoch % self.print_per_iter == 0) and (self.epoch != 0):
                self.episode_number.append(self.epoch)
                self.episode_reward.append(score_sum/self.print_per_iter)
                print("Agent:{}, n_episode: {}, score: {:.1f}, n_buffer: {}, eps: {:.1f}%, loss: {} ".format(
                    model_name, self.epoch, score_sum / self.print_per_iter, len(self.memory_replay),
                    self.epsilon * 100, self.episode_loss[-1]))
                # self._monitor_gradients()

            if (self.epoch % self.checkpoint_per_iter == 0) and (self.epoch != 0):
                save_checkpoint(
                    model_checkpoint(self.Q_target.state_dict(), self.optimizer.state_dict(),self.epoch, self.epsilon,
                                     False, self.episode_number, self.episode_reward, self.episode_loss),
                    checkpoint_filepath)
                self.env.checkpoint()

            self.epoch += 1
            current_epochs_counter += 1

    def _run_epoch(self, env: ExploreKitOuterEnv, dataset_name: str):
        s = env.reset(dataset_name)
        score = 0
        obs = s
        done = False

        for t in range(self.max_step):
            available_actions_vec = env.get_available_actions_vector()
            # Get action
            assert (available_actions_vec.sum() != 0), \
                (f'available actions is all zeroed!!! {self.epoch=}, {t=}, {self.reward_sma=}, '
                 f'{self.episode_loss}, {env.selected_features_names=}, {env.logger}, '
                 f'{env.generated_features_names}')

            a = self.Q.sample_action(torch.from_numpy(obs).float().to(device), self.epsilon,
                                     available_actions_vec, training=True)

            # Do action
            s_prime, r, done, partially_done = env.step(a)
            obs_prime = s_prime

            self.memory_replay.put(Transition(state=obs, action=a, next_state=obs_prime, reward=r, done=done))

            obs = obs_prime

            score += r
            if done:
                break

        return score

    def train_net(self, device=None):
        assert device is not None, "None Device input: device should be selected."

        # Get batch from replay buffer
        obss, actions, rewards, next_obss, dones = self.memory_replay.sample()

        obss = torch.as_tensor(obss, dtype=torch.float32, device=device)
        next_obss = torch.as_tensor(next_obss, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        dones = torch.as_tensor(dones, dtype=torch.long, device=device)

        # target network
        with torch.no_grad():
            q_target = self.Q_target(next_obss)
            q_target_max = q_target.max(1)[0]
            targets = rewards + self.gamma * q_target_max * (1 - dones)

        # policy network
        q_values = self.Q(obss)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze()

        # Multiply Importance Sampling weights to loss
        loss = F.smooth_l1_loss(q_values, targets)

        if np.isnan(loss.item()) or np.isinf(loss.item()):
            self._print_tensors(obss=obss, next_obss=next_obss, actions=actions, rewards=rewards,
                                dones=dones, q_target=q_target, targets=targets, q_values=q_values)

        # Update Network
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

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
            model_checkpoint(self.Q_target.state_dict(), self.optimizer.state_dict(), self.epoch, self.epsilon,
                             finished_gracefully, self.episode_number, self.episode_reward, self.episode_loss),
            checkpoint_filepath
        )
        save_model(self.Q_target, model_parameters_filepath.replace('.pth', '') +
                                   + '.pth')

    def _monitor_gradients(self):
        # Monitor gradients
        for name, param in self.Q.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm(2).item()
                print(f"Epoch {self.epoch}, Layer: {name}, Gradient Norm: {grad_norm}")

    def _print_tensors(self, **kwargs):
        for key, value in kwargs.items():
            print(f'{key}: nan:{torch.any(torch.isnan(value))}, inf: {torch.any(torch.isinf(value))}')