import numpy as np
import torch

from RL.MemoryReplay import MemoryReplayDQN, Transition, ReplayBufferPaddedEpisodes, PriorityReplayBufferPaddedEpisodes, \
    EpisodeBuffer


def test_MemoryReplayDQN():
    mr = MemoryReplayDQN(capacity=10, batch_size=5)
    for i in range(100):
        mr.put(
            Transition(state=np.arange(i, i + 5), action=i, next_state=np.arange(i, i + 5), reward=1.5 * i, done=True))

    observations, actions, rewards, next_observations, dones = mr.sample()
    observations = torch.as_tensor(observations, dtype=torch.float32)
    next_observations = torch.as_tensor(next_observations, dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.long)
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.long)
    print(observations, actions, rewards, next_observations, dones)

def test_PriorityReplayBufferPaddedEpisodes():
    """we insert series of episodes, more than the PriorityReplayBuffer size so, it's going to keep
    only the highest rewarded episodes.
    We calculate separately the expected sum of the top episodes' reward and compare it to the actual sum."""
    episodes_to_insert = 10
    buffer_size = 5
    env_obs_size = 10
    max_episode_length = 5
    prb = PriorityReplayBufferPaddedEpisodes(buffer_size=buffer_size, max_episode_length=max_episode_length,
                                             batch_size=buffer_size, env_obs_size=env_obs_size)
    for i in range(episodes_to_insert):
        episode_buffer = EpisodeBuffer()
        for j in range(max_episode_length):
            episode_buffer.put(
                Transition(state=np.arange(i, i + env_obs_size), action=i,
                           next_state=np.arange(i, i + env_obs_size), reward=float(i)/max_episode_length, done=True))
        prb.put(episode_buffer)

    observations, actions, rewards, next_observations, dones, seq_len = prb.sample()

    expected_reward = 0
    for i in range(episodes_to_insert - buffer_size, episodes_to_insert):
        expected_reward += i
    print(f'{expected_reward=}')
    print(f'actual_reward={np.sum(rewards)}')
    assert (int(np.sum(rewards)) == expected_reward), "rewards should be equal"


def main():
    test_PriorityReplayBufferPaddedEpisodes()



if __name__ == '__main__':
    main()