from __future__ import annotations
import collections
import copy
import heapq
import random
import sys
from typing import Tuple, List, Dict, NamedTuple, TypeVar, Generic, Optional

import numpy as np

Transition = NamedTuple(
    "Transition",
    [('state', np.ndarray), ('action', int), ('next_state', np.ndarray), ('reward', float), ('done', bool)])

class MemoryReplayDQN:
    """Episode memory for recurrent agent"""

    def __init__(self, capacity, batch_size):
        self.capacity = capacity
        self.batch_size = batch_size
        self.memory = collections.deque(maxlen=capacity)

    def put(self, transition: Transition):
        self.memory.append(transition)

    def sample(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """ return (observations, actions, rewards, next_observations, dones) """
        transitions: List[Transition] = random.sample(self.memory, self.batch_size)
        batch = Transition(*zip(*transitions))
        return (
            np.array(batch.state, dtype=np.float32),
            np.array(batch.action, dtype=np.int32),
            np.array(batch.reward, dtype=np.float32),
            np.array(batch.next_state, dtype=np.float32),
            np.array(batch.done, dtype=np.bool_)
        )


    def __len__(self):
        return len(self.memory)


class EpisodeBuffer:
    """A simple numpy replay buffer."""

    def __init__(self):
        self.obs = []
        self.action = []
        self.reward = []
        self.next_obs = []
        self.done = []
        self._overall_reward = -1000

    def __lt__(self, other):
        return self.get_reward_for_priority() < other.get_reward_for_priority()

    # negative reward will become 0 and positive reward will become
    # negative because lower is better in heapq
    def get_reward_for_priority(self):
        if self._overall_reward != -1000:
            return self._overall_reward

        self._overall_reward = sum(self.reward)
        return self._overall_reward

    def put(self, transition: Transition):
        self.obs.append(transition.state)
        self.action.append(transition.action)
        self.reward.append(transition.reward)
        self.next_obs.append(transition.next_state)
        self.done.append(transition.done)

    def sample(self, random_update=False, lookup_step=None, idx=None) -> Dict[str, np.ndarray]:
        obs = np.array(self.obs)
        action = np.array(self.action)
        reward = np.array(self.reward)
        next_obs = np.array(self.next_obs)
        done = np.array(self.done)

        if random_update is True:
            obs = obs[idx:idx + lookup_step]
            action = action[idx:idx + lookup_step]
            reward = reward[idx:idx + lookup_step]
            next_obs = next_obs[idx:idx + lookup_step]
            done = done[idx:idx + lookup_step]

        return dict(obs=obs,
                    acts=action,
                    rews=reward,
                    next_obs=next_obs,
                    done=done)

    def copy(self) -> EpisodeBuffer:
        return copy.deepcopy(self)

    def __len__(self) -> int:
        return len(self.obs)


_T = TypeVar('_T')
class PriorityQueue(Generic[_T]):
    """Save the 'N' best episodes, if the appended episode smaller than the smallest
    episode then it won't be added to the queue"""

    def __init__(self, max_size: int):
        assert max_size > 0
        self._max_size = max_size
        self._items = []
        heapq.heapify(self._items)

    def append(self, item: _T):
        if len(self._items) < self._max_size:
            heapq.heappush(self._items, item)
        else:
            heapq.heappushpop(self._items, item)

    def sample(self, sample_size: int) -> list[_T]:
        return random.sample(self._items, sample_size)

    def get_all_episodes(self) -> list[_T]:
        return self._items

    def get_min_episode(self) -> _T:
        return self._items[0]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, i):
        return self._items[i]


class HybridQueue:
    """Episode memory that combines saving latest episode and best episodes"""

    def __init__(self, capacity: int, best_episodes_capacity: int):
        self.capacity = capacity
        self.best_episodes_capacity = best_episodes_capacity
        self.last_episodes = collections.deque(maxlen=capacity)
        self.best_episodes = PriorityQueue(max_size=best_episodes_capacity)

    def append(self, episode: EpisodeBuffer):
        self.last_episodes.append(episode)

        if (len(self.best_episodes) < self.best_episodes_capacity or
            episode.get_reward_for_priority() > self.best_episodes.get_min_episode().get_reward_for_priority()) and \
                episode.get_reward_for_priority() > 0.0:
            self.best_episodes.append(episode)

    def sample(self, sample_size: int):
        best_batch_size = min(self.best_episodes_capacity, sample_size // 2, len(self.best_episodes))

        # if len(self.best_episodes) >= best_batch_size:
        best_samples = self.best_episodes.sample(best_batch_size)
        # else:
        #     best_samples = self.best_episodes.get_all_episodes()

        last_samples = random.sample(self.last_episodes, sample_size - best_batch_size)

        return best_samples + last_samples

    def __len__(self):
        """Return the current size of the replay buffer."""
        return len(self.last_episodes)


class EpisodeMemory:
    """Episode memory for recurrent agent"""

    def __init__(self, random_update=False,
                 max_epi_num=100, max_epi_len=500,
                 batch_size=1,
                 lookup_step=None):
        self.random_update = random_update  # if False, sequential update
        self.max_epi_num = max_epi_num
        self.max_epi_len = max_epi_len
        self.batch_size = batch_size
        self.lookup_step = lookup_step

        if (random_update is False) and (self.batch_size > 1):
            sys.exit(
                'It is recommend to use 1 batch for sequential update, if you want, erase this code block and modify code')

        # self.memory = collections.deque(maxlen=self.max_epi_num)
        # self.memory = PriorityQueue(max_size=self.max_epi_num)
        self.memory = HybridQueue(capacity=self.max_epi_num, best_episodes_capacity=self.max_epi_num // 4)

    def put(self, episode: EpisodeBuffer):
        self.memory.append(episode)

    def sample(self) -> List[EpisodeBuffer]:
        sampled_buffer = []

        ##################### RANDOM UPDATE ############################
        if self.random_update:  # Random upodate
            sampled_episodes = self.memory.sample(self.batch_size)
            # sampled_episodes = random.sample(self.memory, self.batch_size)

            check_flag = True  # check if every sample data to train is larger than batch size
            min_step = self.max_epi_len

            for episode in sampled_episodes:
                min_step = min(min_step, len(episode))  # get minimum step from sampled episodes

            for episode in sampled_episodes:
                if min_step > self.lookup_step:  # sample buffer with lookup_step size
                    idx = np.random.randint(0, len(episode) - self.lookup_step + 1)
                    sample = episode.sample(random_update=self.random_update, lookup_step=self.lookup_step, idx=idx)
                    sampled_buffer.append(sample)
                else:
                    idx = np.random.randint(0, len(episode) - min_step + 1)  # sample buffer with minstep size
                    sample = episode.sample(random_update=self.random_update, lookup_step=min_step, idx=idx)
                    sampled_buffer.append(sample)

        ##################### SEQUENTIAL UPDATE ############################
        else:  # Sequential update
            idx = np.random.randint(0, len(self.memory))
            sampled_buffer.append(self.memory[idx].sample(random_update=self.random_update))

        return sampled_buffer, len(sampled_buffer[0]['obs'])  # buffers, sequence_length

    def __len__(self):
        return len(self.memory)


class ReplayBufferPaddedEpisodes:
    """
    Fifo Replay Buffer that stores entire episode
    """
    def __init__(self, buffer_size: int, max_episode_length: int, batch_size: int, env_obs_size: int):
        self.buffer_size = buffer_size
        self.env_obs_size = env_obs_size
        self.batch_size = batch_size
        self.max_episode_steps = max_episode_length
        self.fill_mask = 0.0
        self.running_size = 0

        self.obss = np.full([self.buffer_size, self.max_episode_steps, self.env_obs_size],
                            self.fill_mask,
                            np.float32)
        self.next_obss = np.full([self.buffer_size, self.max_episode_steps, self.env_obs_size],
                                 self.fill_mask,
                                 np.float32)

        self.actions = np.zeros([self.buffer_size, self.max_episode_steps], dtype=np.uint8)
        self.rewards = np.zeros([self.buffer_size, self.max_episode_steps], dtype=np.float32)
        self.dones = np.ones([self.buffer_size, self.max_episode_steps], dtype=np.bool_)

        self.episode_lengths = np.zeros([self.buffer_size], dtype=np.uint8)

        self.pos = [0, 0]

    def put(self, episode: EpisodeBuffer):
        assert len(episode.obs) == len(episode.action) == len(episode.reward) == len(episode.done) == len(episode.next_obs)
        episode_len = len(episode.obs)
        episode_idx = self.pos[0] % self.buffer_size
        self._clean_episode(episode_idx)

        self.obss[episode_idx, :episode_len] = np.array(episode.obs, dtype=np.float32)
        self.next_obss[episode_idx, :episode_len] = np.array(episode.next_obs, dtype=np.float32)
        self.actions[episode_idx, :episode_len] = np.array(episode.action, dtype=np.uint8)
        self.rewards[episode_idx, :episode_len] = np.array(episode.reward, dtype=np.float32)
        self.dones[episode_idx, :episode_len] = np.array(episode.done, dtype=np.bool_)
        self.episode_lengths[episode_idx] = len(episode.obs)
        self.pos = [self.pos[0] + 1, self.pos[1]]
        self.running_size += 1

    def _clean_episode(self, episode_idx):
        self.obss[episode_idx] = np.full([self.max_episode_steps, self.env_obs_size], self.fill_mask, np.float32)
        self.next_obss[episode_idx] = np.full([self.max_episode_steps, self.env_obs_size], self.fill_mask, np.float32)
        self.actions[episode_idx] = np.zeros([self.max_episode_steps], dtype=np.uint8)
        self.rewards[episode_idx] = np.zeros([self.max_episode_steps], dtype=np.float32)
        self.dones[episode_idx] = np.ones([self.max_episode_steps], dtype=np.bool_)
        self.episode_lengths[episode_idx] = 0

    def sample(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        episodes_idxes = random.sample(range(0, min(self.running_size, self.buffer_size)), self.batch_size)
        # transition_starts = np.array(
        #     [
        #         random.randint(0, self.episode_lengths[idx]) for idx in episodes_idxes
        #     ]
        # )
        return (
            self.obss[episodes_idxes],
            self.actions[episodes_idxes],
            self.rewards[episodes_idxes],
            self.next_obss[episodes_idxes],
            self.dones[episodes_idxes],
            self.episode_lengths[episodes_idxes]
        )

    def __len__(self):
        # return self.pos[0]
        return self.running_size


IndexPriority = NamedTuple(
    "IndexPriority",
    [('value', int), ('index', int)])

class PriorityReplayBufferPaddedEpisodes:
    """
    Prioritized Replay Buffer that stores entire episode
    """
    def __init__(self, buffer_size: int, max_episode_length: int, batch_size: int, env_obs_size: int):
        self.inner_buffer = ReplayBufferPaddedEpisodes(buffer_size, max_episode_length, batch_size, env_obs_size)
        self.priority_queue = PriorityQueue[IndexPriority](buffer_size)
        self.buffer_size = buffer_size

    def put(self, episode: EpisodeBuffer, priority_value: Optional[float] = None):
        if priority_value is None:
            priority_value = episode.get_reward_for_priority()
        if len(self.priority_queue) < self.buffer_size:
            self.priority_queue.append(IndexPriority(value=priority_value,
                                                     index=self.inner_buffer.pos[0]))
            self.inner_buffer.put(episode)
            return

        lowest_priority_episode = self.priority_queue.get_min_episode()
        if priority_value < lowest_priority_episode.value:
            return

        self.inner_buffer.pos = [lowest_priority_episode.index, self.inner_buffer.pos[1]]
        self.inner_buffer.put(episode)
        self.priority_queue.append(IndexPriority(value=priority_value,
                                                 index=lowest_priority_episode.index))

    def sample(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.inner_buffer.sample()

    def __len__(self):
        return len(self.inner_buffer)


class HybridReplayBuffer:
    """
        Combination of *Prioritized Replay Buffer* and *Replay Buffer*
    """
    def __init__(self, buffer_size: int, max_episode_length: int, batch_size: int,
                 env_obs_size: int, priority_ratio_of_batch_size: float):
        self.priority_ratio_of_batch_size = priority_ratio_of_batch_size
        batch_size_of_normal_buffer = int((1-priority_ratio_of_batch_size)*batch_size)
        batch_size_of_priority_buffer = batch_size - batch_size_of_normal_buffer
        self.last_episodes = ReplayBufferPaddedEpisodes(buffer_size=buffer_size,
                                                        max_episode_length=max_episode_length,
                                                        batch_size=batch_size_of_normal_buffer,
                                                        env_obs_size=env_obs_size)
        self.best_episodes = PriorityReplayBufferPaddedEpisodes(
                                            buffer_size=int(priority_ratio_of_batch_size * buffer_size),
                                            max_episode_length=max_episode_length,
                                            batch_size=batch_size_of_priority_buffer,
                                            env_obs_size=env_obs_size)

    def put(self, episode: EpisodeBuffer, priority_value: Optional[float] = None):
        self.best_episodes.put(episode, priority_value=priority_value)
        self.last_episodes.put(episode)

    def sample(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        observations, actions, rewards, next_observations, dones, seq_len = self.last_episodes.sample()
        observations2, actions2, rewards2, next_observations2, dones2, seq_len2 = self.best_episodes.sample()
        return (
            np.concatenate([observations, observations2], axis=0),
            np.concatenate([actions, actions2], axis=0),
            np.concatenate([rewards, rewards2], axis=0),
            np.concatenate([next_observations, next_observations2], axis=0),
            np.concatenate([dones, dones2], axis=0),
            np.concatenate([seq_len, seq_len2], axis=0)
        )

    def __len__(self):
        return len(self.last_episodes)

