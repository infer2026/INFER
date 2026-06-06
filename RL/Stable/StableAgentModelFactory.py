from abc import ABC, abstractmethod

from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm

from RL.Stable.CustomActorCriticPolicy import CustomActorCriticPolicy
from RL.Stable.CustomDQN import CustomDQN
from RL.Stable.CustomPPO import CustomPPO
from RL.Stable.CustomQNetwork import CustomDQNPolicy


class ModelFactory(ABC):

    @abstractmethod
    def get_class(self, env) -> BaseAlgorithm:
        pass
    @abstractmethod
    def get_name(self) -> str:
        pass

class DQNFactory(ModelFactory):

    learning_rate = 3e-4
    buffer_size = 3000

    train_freq = 16
    gradient_steps = 4

    replay_buffer_kwargs = {'handle_timeout_termination': False}
    target_update_interval = 4

    exploration_fraction = 0.9
    exploration_initial_eps = 0.9
    exploration_final_eps = 0.005

    def get_class(self, env):
        return CustomDQN(CustomDQNPolicy, env, learning_rate=self.learning_rate, buffer_size=self.buffer_size,
                  train_freq=self.train_freq, gradient_steps=self.gradient_steps,
                  replay_buffer_kwargs=self.replay_buffer_kwargs, target_update_interval=self.target_update_interval,
                  exploration_fraction=self.exploration_fraction, exploration_initial_eps=self.exploration_initial_eps,
                  exploration_final_eps=self.exploration_final_eps,)

    def get_name(self):
        return "DQN"

class PPOFactory(ModelFactory):
    n_steps = 64

    def get_class(self, env):
        return CustomPPO(CustomActorCriticPolicy, env, n_steps=self.n_steps,
                         policy_kwargs={'env': env, 'net_arch': dict(pi=[256, 256], vf=[256, 256]), 'use_expln': True})

    def get_name(self):
        return "PPO"
